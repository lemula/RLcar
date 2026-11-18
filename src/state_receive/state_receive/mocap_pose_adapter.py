"""Receive LuMo state_receive frames without sending server control requests."""

import copy
import json
import uuid
import math
import time

from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy._rclpy_pybind11 import RCLError
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float32, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .pipeline_diagnostics import attach_trace, close_trace, trace_event, trace_publish
from .local_frame import LocalOrigin
from .mocap_state import MocapConfig, MocapStateProcessor
from .sdk import LuMoSDKClient


class MocapPoseAdapter(Node):
    def __init__(self):
        super().__init__("mocap_pose_adapter")
        defaults = {
            "server_ip": "10.21.3.174", "server_port": 6868,
            "rigid_body_id": -1, "rigid_body_name": "",
            "position_scale": 0.001,
            "rear_axle_in_rigid_m": [-0.7, 0.0, 0.0],
            "world_from_mocap_quaternion": [0.0, 0.0, 0.0, 1.0],
            "vehicle_in_rigid_quaternion": [0.0, 0.0, 0.0, 1.0],
            "output_frame_id": "mocap_world",
            "output_child_frame_id": "rear_axle",
            "output_odom_topic": "/vehicle/odometry",
            "estimated_speed_topic": "/vehicle/estimated_speed",
            "state_valid_topic": "/vehicle/localization_valid",
            "velocity_window": 0.15, "velocity_min_duration": 0.05,
            "max_sample_gap": 0.25, "max_abs_speed": 3.0,
            "max_position_step": 0.3, "state_timeout": 0.20,
            "source_timestamp_field": "TimeStamp",
            "source_timestamp_scale": 0.0,
            "source_timestamp_is_unix": False, "max_source_age": 0.20,
            "receive_rate": 240.0, "publish_tf": True,
            "local_frame_enabled": False, "local_frame_id": "tracking_local",
            "local_odom_topic": "/vehicle/local_odometry",
            "local_valid_topic": "/vehicle/localization_valid_local",
            "local_origin_topic": "/vehicle/local_origin",
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)

        def value(name):
            return self.get_parameter(name).value

        self.processor = MocapStateProcessor(MocapConfig(
            **{key: value(key) for key in MocapConfig.__dataclass_fields__}
        ))
        self.state_timeout = float(value("state_timeout"))
        receive_rate = float(value("receive_rate"))
        if not 1.0 <= receive_rate <= 2000.0 or self.state_timeout <= 0:
            raise ValueError("invalid receive_rate or state_timeout")
        self.world_frame = str(value("output_frame_id"))
        self.child_frame = str(value("output_child_frame_id"))
        qos = QoSProfile(depth=1)
        self.odom_pub = self.create_publisher(
            Odometry, str(value("output_odom_topic")), qos)
        self.speed_pub = self.create_publisher(
            Float32, str(value("estimated_speed_topic")), qos)
        self.valid_pub = self.create_publisher(
            Bool, str(value("state_valid_topic")), qos)
        self.raw_pose_pub = self.create_publisher(
            PoseStamped, "/mocap/rigid_body_pose", qos)
        self.status_pub = self.create_publisher(
            String, "/mocap/status", 1)
        self.tf_broadcaster = (
            TransformBroadcaster(self) if value("publish_tf") else None)
        self.local_enabled = bool(value("local_frame_enabled"))
        self.local_frame = str(value("local_frame_id"))
        self.local_origin = None
        self.local_session = uuid.uuid4().hex
        self.local_pub = self.local_valid_pub = self.origin_pub = None
        self.origin_tf = None
        if self.local_enabled:
            if not self.local_frame or self.local_frame in (self.world_frame, self.child_frame):
                raise ValueError("local frame must differ from world and vehicle frames")
            for local, world in [("local_odom_topic", "output_odom_topic"),
                                 ("local_valid_topic", "state_valid_topic")]:
                if self.resolve_topic_name(str(value(local))) == self.resolve_topic_name(str(value(world))):
                    raise ValueError("world and local output topics must differ")
            self.local_pub = self.create_publisher(Odometry, str(value("local_odom_topic")), qos)
            self.local_valid_pub = self.create_publisher(Bool, str(value("local_valid_topic")), qos)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.origin_pub = self.create_publisher(String, str(value("local_origin_topic")), latched)
            self.origin_tf = StaticTransformBroadcaster(self) if value("publish_tf") else None
        self.last_sample_time = None
        self.valid = False
        self.reason = "waiting for a tracked rigid-body stream"
        self.status = {}
        self.sdk = LuMoSDKClient
        port = int(value("server_port"))
        if not 1 <= port <= 65535:
            raise ValueError("invalid server_port")
        self.sdk.Init()
        self.sdk.subscriber.setsockopt(self.sdk.zmq.LINGER, 0)
        if port == 6868:
            self.sdk.Connnect(str(value("server_ip")))
        else:
            # Same subscription as Connnect(), with a configurable test port.
            self.sdk.subscriber.setsockopt(self.sdk.zmq.CONFLATE, 1)
            self.sdk.subscriber.connect(
                f"tcp://{value('server_ip')}:{port}")
            self.sdk.subscriber.setsockopt_string(self.sdk.zmq.SUBSCRIBE, "")
        attach_trace(self)
        self.diagnostic_outage = None
        self.create_timer(1.0 / receive_rate, self.receive_callback)
        self.create_timer(0.05, self.watchdog)
        self.create_timer(0.5, self.publish_status)
        self.get_logger().info(
            f"Read-only LuMo subscriber: {value('server_ip')}:{port}; "
            f"{self.world_frame} -> {self.child_frame}. "
            "No broadcast configuration, recording or evaluation requests.")


    def set_invalid(self, reason):
        changed = getattr(self, 'valid', False) or getattr(self, 'reason', None) != reason
        if getattr(self, 'diagnostic_outage', None) is None:
            self.diagnostic_outage = dict(reason=reason, monotonic_ns=time.monotonic_ns(),
                                         wall_time_ns=time.time_ns(),
                                         frame_id=getattr(self, 'status', {}).get('frame_id'))
        if changed:
            trace_event(self, 'validity_transition', important=True, valid=False,
                        reason=reason, root=self.diagnostic_outage,
                        last_frame=getattr(self, 'status', {}))
        self.valid = False
        self.reason = reason
        self.valid_pub.publish(Bool(data=False))
        if self.local_valid_pub is not None:
            self.local_valid_pub.publish(Bool(data=False))

    def receive_callback(self):
        from google.protobuf.message import DecodeError

        trace_event(self, 'receive_callback')
        try:
            frame = self.sdk.ReceiveData(1, observer=lambda stage, **fields:
                                         trace_event(self, stage, **fields))
        except (DecodeError, self.sdk.zmq.ZMQError) as error:
            trace_event(self, "receive_error", important=True, reason=str(error))
            self.processor.invalidate()
            self.set_invalid(f"receive/decode error: {error}")
            return
        if frame is None:
            return
        receive_time = time.monotonic()
        self.status = {
            "frame_id": int(frame.FrameId),
            "source_timestamp": int(frame.TimeStamp),
            "camera_sync_time": int(frame.uCameraSyncTime),
            "broadcast_time": int(frame.uBroadcastTime),
            "rigid_bodies": [
                {"id": int(r.Id), "name": r.Name, "tracked": bool(r.IsTrack),
                 "quality_grade": int(r.QualityGrade)}
                for r in frame.rigidBodys],
        }
        trace_event(self, 'validation_enter', frame_id=int(frame.FrameId),
                    previous_frame_id=self.processor.last_frame_id,
                    previous_source_timestamp=self.processor.last_source_timestamp,
                    previous_receive_time=self.processor.last_receive_time)
        try:
            state = self.processor.process(frame, receive_time, time.time())
        except (ValueError, ArithmeticError) as error:
            trace_event(self, "validation_reject", frame_id=int(frame.FrameId), reason=str(error))
            self.set_invalid(str(error))
            return
        samples = self.processor.samples
        trace_event(self, 'validation_accept', frame_id=int(frame.FrameId),
                    source_timestamp=state.source_timestamp,
                    velocity_ready=state.velocity_ready, sample_count=len(samples),
                    sample_span_s=0. if not samples else samples[-1][0]-samples[0][0])
        self.last_sample_time = receive_time
        self.status["selected_id"] = state.rigid_body_id
        self.status["selected_source_timestamp"] = state.source_timestamp
        stamp = self.get_clock().now().to_msg()
        cfg = self.processor.config
        if cfg.source_timestamp_is_unix:
            source_seconds = state.source_timestamp * cfg.source_timestamp_scale
            stamp.sec = int(source_seconds)
            stamp.nanosec = int((source_seconds - stamp.sec) * 1.0e9)
        raw = PoseStamped()
        raw.header.stamp = stamp
        raw.header.frame_id = self.world_frame
        raw.pose.position.x, raw.pose.position.y, raw.pose.position.z = (
            state.rigid_position)
        q = state.rigid_orientation
        (raw.pose.orientation.x, raw.pose.orientation.y,
         raw.pose.orientation.z, raw.pose.orientation.w) = q
        trace_publish(self, self.raw_pose_pub, raw, "raw_pose_publish", frame_id=state.frame_id)
        if not state.velocity_ready:
            self.set_invalid("warming up rear-axle velocity estimate")
            return
        odom = Odometry()
        odom.header = raw.header
        odom.child_frame_id = self.child_frame
        odom.pose.pose.position.x = state.position[0]
        odom.pose.pose.position.y = state.position[1]
        odom.pose.pose.position.z = state.position[2]
        qz, qw = math.sin(state.yaw / 2), math.cos(state.yaw / 2)
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = state.longitudinal_speed
        odom.twist.twist.linear.y = state.lateral_speed
        odom.twist.twist.angular.z = state.yaw_rate
        # Covariance is not measured. Large unobserved-axis variance is explicit.
        for index in (14, 21, 28):
            odom.pose.covariance[index] = 1.0e6
        trace_publish(self, self.odom_pub, odom, "world_odom_publish", frame_id=state.frame_id)
        if self.local_enabled:
            self.publish_local(odom, state)
        self.speed_pub.publish(Float32(data=state.longitudinal_speed))
        if self.tf_broadcaster is not None:
            transform = TransformStamped()
            transform.header = odom.header
            transform.child_frame_id = self.child_frame
            transform.transform.translation.x = state.position[0]
            transform.transform.translation.y = state.position[1]
            transform.transform.translation.z = state.position[2]
            transform.transform.rotation = odom.pose.pose.orientation
            self.tf_broadcaster.sendTransform(transform)
        if not self.valid:
            trace_event(self, 'validity_transition', important=True, valid=True,
                        frame_id=state.frame_id,
                        recovered_from=getattr(self, 'diagnostic_outage', None))
        self.diagnostic_outage = None
        self.valid = True
        self.reason = "tracked, advancing and velocity-ready"
        trace_publish(self, self.valid_pub, Bool(data=True), "world_valid_publish", frame_id=state.frame_id)

    def publish_local(self, odom, state):
        if self.local_origin is None:
            stamp_ns = odom.header.stamp.sec * 10**9 + odom.header.stamp.nanosec
            self.local_origin = LocalOrigin(*state.position, state.yaw,
                world_frame=self.world_frame, local_frame=self.local_frame,
                session_id=self.local_session, stamp_ns=stamp_ns)
            self.origin_pub.publish(String(data=json.dumps(self.local_origin.as_dict(), allow_nan=False)))
            if self.origin_tf is not None:
                transform = TransformStamped()
                transform.header = copy.deepcopy(odom.header)
                transform.child_frame_id = self.local_frame
                transform.transform.translation.x = self.local_origin.x
                transform.transform.translation.y = self.local_origin.y
                transform.transform.translation.z = self.local_origin.z
                transform.transform.rotation.z = math.sin(self.local_origin.yaw / 2)
                transform.transform.rotation.w = math.cos(self.local_origin.yaw / 2)
                # Keep world -> rear_axle. Only add world -> tracking_local.
                scoped = copy.deepcopy(transform)
                scoped.child_frame_id = self.local_origin.session_frame
                self.origin_tf.sendTransform([transform, scoped])
        position, yaw = self.local_origin.to_local(state.position, state.yaw)
        local = copy.deepcopy(odom)
        # Bind every sample to its origin even if DDS delivers metadata later.
        local.header.frame_id = self.local_origin.session_frame
        local.pose.pose.position.x, local.pose.pose.position.y, local.pose.pose.position.z = position
        local.pose.pose.orientation.z = math.sin(yaw / 2)
        local.pose.pose.orientation.w = math.cos(yaw / 2)
        # Twist is already in rear_axle, so do not rotate it a second time.
        # Pose covariance uses equal/unmeasured XY and roll/pitch values here.
        trace_publish(self, self.local_pub, local, "local_odom_publish", frame_id=getattr(state, "frame_id", None))
        trace_publish(self, self.local_valid_pub, Bool(data=True), "local_valid_publish", frame_id=getattr(state, "frame_id", None))

    def watchdog(self):
        trace_event(self, "watchdog_callback")
        if self.last_sample_time is None or (
                time.monotonic() - self.last_sample_time > self.state_timeout):
            self.processor.invalidate()
            self.set_invalid("no fresh tracked rigid-body state")

    def publish_status(self):
        data = dict(self.status)
        data["sdk_module"] = self.sdk.__file__
        data["ros_package"] = "state_receive"
        data.update(valid=self.valid, reason=self.reason,
                    local_frame_enabled=self.local_enabled,
                    local_origin=None if self.local_origin is None else self.local_origin.as_dict(),
                    source_timestamp_field=self.processor.config.source_timestamp_field,
                    source_timestamp_scale=self.processor.config.source_timestamp_scale,
                    receive_age=None if self.last_sample_time is None else
                    time.monotonic() - self.last_sample_time,
                    timestamp_mode=("synchronized_unix" if
                                    self.processor.config.source_timestamp_is_unix
                                    else "local_receive_time"))
        self.status_pub.publish(String(data=json.dumps(data, allow_nan=False)))

    def close_receiver(self):
        close_trace(self)
        self.sdk.subscriber.close(linger=0)
        self.sdk._context.term()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MocapPoseAdapter()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            try:
                if rclpy.ok():
                    node.set_invalid("receiver stopped")
            except RCLError:
                # SIGINT may invalidate the context between the validity publishes.
                if rclpy.ok():
                    raise
            finally:
                node.close_receiver()
                node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
