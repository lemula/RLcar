"""Bounded, asynchronous pipeline evidence. This module never changes validity.

Monotonic timestamps compare stages on one host; wall timestamps align external
captures. A publish-return event is NOT a DDS delivery acknowledgement.
"""

from collections import Counter, deque
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import queue
import threading
import time


class PipelineTrace:
    def __init__(self, component, root, max_bytes=16*1024*1024,
                 backups=3, queue_size=8192):
        self.component = component
        self.pid = os.getpid()
        name = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.directory = Path(root).expanduser() / f'{name}_{component}_{self.pid}'
        self.directory.mkdir(parents=True, exist_ok=False)
        self.path = self.directory / 'trace.jsonl'
        self.handler = RotatingFileHandler(
            self.path, maxBytes=max_bytes, backupCount=backups, encoding='utf-8')
        self.handler.setFormatter(logging.Formatter('%(message)s'))
        self.lock = threading.Lock()
        self.counts, self.last, self.max_gap_ms = Counter(), {}, {}
        self.latest = {}
        self.important = deque(maxlen=256)
        self.dropped = self.write_errors = self.important_dropped = 0
        self.error = None
        self.closed = False
        self.pending = queue.Queue(maxsize=queue_size)
        self.stopping = threading.Event()
        self.worker = threading.Thread(target=self._write, daemon=True,
                                       name=f'pipeline-{component}')
        self.worker.start()
        self.record('trace_started', schema_version=1,
                    clock_note='monotonic is host-local; source clock is not assumed synchronized')

    def record(self, stage, important=False, **fields):
        mono, wall = time.monotonic_ns(), time.time_ns()
        with self.lock:
            if self.closed:
                return
            self.counts[stage] += 1
            previous = self.last.get(stage)
            gap = None if previous is None else (mono-previous)/1e6
            self.last[stage] = mono
            if gap is not None:
                self.max_gap_ms[stage] = max(self.max_gap_ms.get(stage, 0.), gap)
            record = dict(component=self.component, pid=self.pid, stage=stage,
                          seq=self.counts[stage], monotonic_ns=mono, wall_time_ns=wall,
                          gap_ms=gap, **fields)
            self.latest[stage] = record
            if important:
                if len(self.important) == self.important.maxlen:
                    self.important_dropped += 1
                self.important.append(record)
            try:
                self.pending.put_nowait(record)
            except queue.Full:
                self.dropped += 1

    def snapshot(self):
        now = time.monotonic_ns()
        with self.lock:
            return dict(component=self.component, pid=self.pid, path=str(self.path),
                        counts=dict(self.counts), max_gap_ms=dict(self.max_gap_ms),
                        age_ms={k: (now-v)/1e6 for k, v in self.last.items()},
                        latest=dict(self.latest), queue_dropped=self.dropped,
                        write_errors=self.write_errors, last_write_error=self.error,
                        important_dropped=self.important_dropped)

    def take_important(self):
        with self.lock:
            values = list(self.important)
            self.important.clear()
            return values

    def _write(self):
        try:
            while not self.stopping.is_set() or not self.pending.empty():
                try:
                    value = self.pending.get(timeout=.1)
                except queue.Empty:
                    continue
                try:
                    line = json.dumps(value, allow_nan=False, ensure_ascii=False)
                    # Invoke directly: Handler.handleError otherwise hides disk errors.
                    if self.handler.shouldRollover(logging.makeLogRecord({'msg': line})):
                        self.handler.doRollover()
                    self.handler.stream.write(line+'\n')
                    self.handler.flush()
                except Exception as error:
                    with self.lock:
                        self.write_errors += 1
                        self.error = str(error)
                finally:
                    self.pending.task_done()
        finally:
            self.handler.close()

    def close(self):
        if self.closed:
            return
        self.record('trace_stopped')
        with self.lock:
            self.closed = True
        self.stopping.set()
        self.worker.join(timeout=2.)
        # A stuck disk must not hold up stopping a controller. Expose incompleteness.
        status = self.snapshot()
        status['writer_still_running'] = self.worker.is_alive()
        if not self.worker.is_alive():
            try:
                (self.directory/'summary.json').write_text(
                    json.dumps(status, ensure_ascii=False, allow_nan=False, indent=2),
                    encoding='utf-8')
            except OSError:
                pass


def attach_trace(node):
    """Called after ordinary configuration succeeds, before spinning the node."""
    defaults = dict(pipeline_diagnostics_enabled=True,
                    pipeline_diagnostics_directory='~/RLcar/results/pipeline_diagnostics',
                    pipeline_diagnostics_max_bytes=16*1024*1024,
                    pipeline_diagnostics_backups=3)
    for key, value in defaults.items():
        node.declare_parameter(key, value)
    node.pipeline_trace = None
    if not node.get_parameter('pipeline_diagnostics_enabled').value:
        return
    try:
        size = int(node.get_parameter('pipeline_diagnostics_max_bytes').value)
        backups = int(node.get_parameter('pipeline_diagnostics_backups').value)
        if size < 4096 or not 1 <= backups <= 20:
            raise ValueError('diagnostic max_bytes >=4096 and backups in [1,20] required')
        node.pipeline_trace = PipelineTrace(
            node.get_name(), str(node.get_parameter('pipeline_diagnostics_directory').value),
            max_bytes=size, backups=backups)
        from std_msgs.msg import String
        status_pub = node.create_publisher(String, '/diagnostics/pipeline_status', 10)
        event_pub = node.create_publisher(String, '/diagnostics/pipeline_events', 100)

        def tick():
            trace = node.pipeline_trace
            trace.record('diagnostic_heartbeat')
            status_pub.publish(String(data=json.dumps(trace.snapshot(), allow_nan=False)))
            for event in trace.take_important():
                event_pub.publish(String(data=json.dumps(event, allow_nan=False)))

        node.create_timer(.5, tick)
        trace_event(node, 'configuration', parameters={
            key: node.get_parameter(key).value for key in (
                'odom_topic', 'localization_valid_topic', 'pose_timeout',
                'max_pose_age', 'localization_valid_timeout', 'state_timeout',
                'server_ip', 'server_port', 'source_timestamp_field',
                'source_timestamp_scale', 'receive_rate', 'output_enabled')
            if node.has_parameter(key)})
        node.get_logger().info('Pipeline trace: '+str(node.pipeline_trace.path))
    except Exception as error:
        close_trace(node)
        node.pipeline_trace = None
        node.get_logger().error('Pipeline diagnostics unavailable: '+str(error))


def trace_event(node, stage, important=False, **fields):
    trace = getattr(node, 'pipeline_trace', None)
    if trace is not None:
        trace.record(stage, important=important, **fields)


def close_trace(node):
    trace = getattr(node, 'pipeline_trace', None)
    if trace is not None:
        trace.close()


def trace_publish(node, publisher, message, stage, **fields):
    if getattr(node, 'pipeline_trace', None) is None:
        publisher.publish(message)
        return
    if hasattr(message, 'header'):
        fields.update(stamp_ns=message.header.stamp.sec*10**9+message.header.stamp.nanosec,
                      frame=message.header.frame_id)
    trace_event(node, stage+'_enter', **fields)
    try:
        publisher.publish(message)
    except Exception as error:
        trace_event(node, stage+'_error', important=True, reason=str(error), **fields)
        raise
    trace_event(node, stage+'_return', **fields)
