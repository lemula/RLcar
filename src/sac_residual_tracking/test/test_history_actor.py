"""Installed actor and a zero-motion ROS cycle with the real ONNX model."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
import pytest
import rclpy
from std_msgs.msg import Bool, Float32

from sac_residual_tracking.history_adapter import HistoryTargetPolicy
from sac_residual_tracking.node import SacTrackingNode


class Sink:
    def __init__(self):
        self.values = []

    def publish(self, message):
        self.values.append(message)


@pytest.mark.parametrize('backend', ['onnx', 'tensorrt'])
def test_installed_actor_matches_reference_output(backend):
    if backend == 'onnx':
        pytest.importorskip('onnxruntime')
    else:
        pytest.importorskip('tensorrt')
        pytest.importorskip('cuda.bindings.runtime')
    model = Path(get_package_share_directory('sac_residual_tracking')) / 'models/history11_anchor_30k_r4'
    policy = HistoryTargetPolicy(model, .05, .5, 20., 2., .1, backend=backend)
    try:
        obs = policy.observe(.02, .03, 0., 0., 0., .45, 0., 0.)
        assert len(obs) == 264
        assert policy.act(obs) == pytest.approx(-.061115581542253494 * 20, abs=1e-5)
        assert hashlib.sha256((model / 'actor.pt').read_bytes()).hexdigest() == policy.sha256
        assert policy.onnx_sha256 == '7017574ec5c5daf63d1a7cc546364e5da8498b83e5406d74d6c2cba9bd4053b6'
        if backend == 'tensorrt':
            assert policy.engine_sha256 == 'd0a228915e3dbb61290d4d47bd08a20eca7b89636290152981f1398125c5c866'
    finally:
        policy.close()


def test_modified_gpu_engine_is_rejected_before_loading(tmp_path):
    model = Path(get_package_share_directory('sac_residual_tracking')) / 'models/history11_anchor_30k_r4'
    for name in ('deployment_config.json', 'actor.pt', 'actor.onnx',
                 'onnx_export.json', 'actor_fp32.plan', 'tensorrt_export.json'):
        shutil.copy2(model / name, tmp_path / name)
    engine = tmp_path / 'actor_fp32.plan'
    contents = bytearray(engine.read_bytes())
    contents[-1] ^= 1
    engine.write_bytes(contents)
    with pytest.raises(ValueError, match='TensorRT engine provenance mismatch'):
        HistoryTargetPolicy(tmp_path, .05, .5, 20., 2., .1, backend='tensorrt')


@pytest.mark.parametrize('backend', ['onnx', 'tensorrt'])
def test_real_actor_ros_preview_keeps_zero_motion(tmp_path, backend):
    if backend == 'onnx':
        pytest.importorskip('onnxruntime')
    else:
        pytest.importorskip('tensorrt')
        pytest.importorskip('cuda.bindings.runtime')
    path = tmp_path / 'path.yaml'
    path.write_text('frame_id: mocap_world\nwaypoints:\n - {x: 0., y: 0.}\n - {x: 4., y: 0.}\n')
    rclpy.init(args=['--ros-args', '-p', 'path_file:=' + str(path),
                     '-p', 'model_backend:=' + backend,
                     '-p', 'compensation_enabled:=true',
                     '-p', 'preview_distance:=0.5'])
    node = SacTrackingNode()
    try:
        assert node.policy is not None and node.model_error is None
        for name in ['steering_pub', 'speed_pub', 'valid_pub', 'state_pub',
                     'preview_pub', 'heading_pub', 'physical_pub', 'goal_pub',
                     'rl_status_pub', 'observation_pub', 'residual_pub']:
            setattr(node, name, Sink())
        odom = Odometry()
        odom.header.frame_id = 'mocap_world'
        odom.child_frame_id = 'rear_axle'
        odom.header.stamp = node.get_clock().now().to_msg()
        odom.pose.pose.position.y = .02
        odom.pose.pose.orientation.w = 1.
        odom.twist.twist.linear.x = .45
        node.odom_callback(odom)
        node.valid_callback(Bool(data=True))
        node.command_callback(Float32(data=0.))
        node.control_loop()
        assert node.reason == 'preview_only: motion output disabled'
        assert node.last_observation.shape == (264,)
        assert node.speed_pub.values[-1].data == 0.
        assert node.steering_pub.values[-1].data == 0.
        assert not node.valid_pub.values[-1].data
        assert node.last_inference_s < .05
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_native_onnx_action_is_scaled_without_a_second_tanh(tmp_path, monkeypatch):
    installed = Path(get_package_share_directory('sac_residual_tracking')) / 'models/history11_anchor_30k_r4'
    for name in ('actor.pt', 'deployment_config.json'):
        shutil.copy2(installed / name, tmp_path / name)
    deployment = (tmp_path / 'deployment_config.json').read_bytes()
    model = b'ONNX session is stubbed for this contract test'
    (tmp_path / 'actor.onnx').write_bytes(model)
    export = {
        'format_version': 1,
        'actor_sha256': json.loads(deployment)['actor_sha256'],
        'deployment_config_sha256': hashlib.sha256(deployment).hexdigest(),
        'onnx_sha256': hashlib.sha256(model).hexdigest(),
        'input_name': 'obs', 'input_shape': [1, 264], 'input_dtype': 'float32',
        'output_name': 'action', 'output_shape': [1, 1], 'output_dtype': 'float32',
        'output_semantics': 'normalized_residual_target',
    }
    metadata = tmp_path / 'onnx_export.json'
    metadata.write_text(json.dumps(export))

    class ActionSession:
        def get_inputs(self):
            return [SimpleNamespace(name='obs', shape=[1, 264], type='tensor(float)')]

        def get_outputs(self):
            return [SimpleNamespace(name='action', shape=[1, 1], type='tensor(float)')]

        def run(self, names, inputs):
            assert names == ['action'] and inputs['obs'].shape == (1, 264)
            return [np.array([[0.8]], dtype=np.float32)]

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        SessionOptions=SimpleNamespace,
        InferenceSession=lambda *args, **kwargs: ActionSession(),
    ))
    policy = HistoryTargetPolicy(tmp_path, .05, .50, 20., 2., .1, backend='onnx')
    assert policy.act(np.zeros(264)) == pytest.approx(16.0)
    metadata.write_text(json.dumps(dict(export, deployment_config_sha256='invalid')))
    with pytest.raises(ValueError, match='ONNX export/checkpoint provenance mismatch'):
        HistoryTargetPolicy(tmp_path, .05, .50, 20., 2., .1, backend='onnx')
