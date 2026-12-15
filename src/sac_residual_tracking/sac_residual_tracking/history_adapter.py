"""Validated history-target Actors with explicit inference backends."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import eth_v2
from .history_target.observations import (
    FEATURE_NAMES, FEATURE_SCALES, PATH_CURVATURE_OFFSETS_M, PATH_DISTANCE_CAP_M,
    PATH_FEATURE_NAMES, PATH_FEATURE_SCALES, PATH_TARGET_PROTOCOL, ObservationHistory,
)


class HistoryTargetPolicy:
    def __init__(self, model_dir, period, preview_distance, total_limit_deg,
                 deployment_limit_deg, deployment_step_deg, backend='tensorrt', *,
                 allow_path_history=False, allow_eth_v2=False):
        self.model_dir = Path(model_dir).expanduser().resolve()
        config_bytes = (self.model_dir / 'deployment_config.json').read_bytes()
        config = json.loads(config_bytes)
        self.protocol = config['policy_protocol']
        path_target = self.protocol == PATH_TARGET_PROTOCOL
        if path_target and not allow_path_history:
            raise ValueError('history_path_target requires the PID SAC controller')
        if path_target and backend not in {'onnx', 'tensorrt'}:
            raise ValueError('history_path_target requires the ONNX or TensorRT backend')
        eth = self.protocol == eth_v2.PROTOCOL
        if eth and (not allow_eth_v2 or config.get('base_controller', {}).get('type') != 'pid'):
            raise ValueError('ETH v2 Actor requires a PID-trained model and PID SAC controller')
        if eth and backend not in {'onnx', 'tensorrt'}:
            raise ValueError('ETH v2 requires the ONNX or TensorRT backend')
        self.window_len = eth_v2.WINDOW if eth else (32 if path_target else 24)
        self.feature_names = list(eth_v2.FEATURES if eth else
                                  FEATURE_NAMES + (PATH_FEATURE_NAMES if path_target else ()))
        feature_scales = (eth_v2.SCALES if eth else
                          FEATURE_SCALES + (PATH_FEATURE_SCALES if path_target else ()))
        self.obs_dim = len(self.feature_names) * self.window_len
        if (config['format_version'] != 1 or self.protocol not in {'history_target', PATH_TARGET_PROTOCOL, eth_v2.PROTOCOL}
                or config['feature_names'] != self.feature_names
                or config['feature_scales'] != list(feature_scales)
                or config['feature_dim'] != len(self.feature_names)
                or config['window_len'] != self.window_len
                or config['obs_dim'] != self.obs_dim or config['action_dim'] != 1
                or config['output_semantics'] != 'normalized_residual_target'
                or config['output_range'] != [-1.0, 1.0]):
            raise ValueError('unsupported history-target input/output contract')
        if path_target:
            path_config = config['path_history']
            if (path_config['curvature_offsets_m'] != list(PATH_CURVATURE_OFFSETS_M)
                    or path_config['remaining_path_distance_cap_m'] != PATH_DISTANCE_CAP_M
                    or config['history_order'] != 'oldest_to_newest'
                    or config['initial_history'] != 'repeat_first_frame'):
                raise ValueError('unsupported path history configuration')
        if eth and (config.get('sensor_packet_features') != list(eth_v2.SENSOR_FEATURES)
                    or config.get('history_order') != 'oldest_to_newest'
                    or config.get('initial_history') != 'repeat_first_frame'
                    or config.get('observation_preprocessing', {}).get('curvature_preview_time_s')
                    != list(eth_v2.PREVIEW_TIMES)
                    or not math.isclose(period, eth_v2.PERIOD, rel_tol=1e-6)):
            raise ValueError('unsupported ETH v2 sensor or history configuration')
        if not math.isclose(float(config['sample_time_s']), period, rel_tol=1e-6):
            raise ValueError('model sample time differs from controller period')
        trained_preview = float(config['base_controller']['preview_distance_m']) if eth else 0.5
        if not math.isclose(preview_distance, trained_preview, rel_tol=1e-6):
            raise ValueError(f'Actor base controller was trained with {trained_preview:g} m preview')
        self.action_limit = float(config['training_residual_target_limit_deg'])
        self.step_limit = float(config['training_residual_rate_limit_deg_per_step'])
        self.total_limit = float(config['training_total_steering_limit_deg'])
        if not all(math.isfinite(v) and v > 0 for v in
                   (self.action_limit, self.step_limit, self.total_limit)):
            raise ValueError('invalid model steering limits')
        if (deployment_limit_deg > self.action_limit or
                deployment_step_deg > self.step_limit or
                total_limit_deg > self.total_limit):
            raise ValueError('deployment steering bounds exceed training bounds')
        self.sha256 = config['actor_sha256']
        if hashlib.sha256((self.model_dir / 'actor.pt').read_bytes()).hexdigest() != self.sha256:
            raise ValueError('actor checkpoint checksum differs from deployment config')
        self.backend = backend
        self.actor = self.session = self.gpu_actor = None
        self.onnx_sha256 = self.engine_sha256 = None
        if backend in {'onnx', 'tensorrt'}:
            export_bytes = (self.model_dir / 'onnx_export.json').read_bytes()
            export = json.loads(export_bytes)
            onnx_path = self.model_dir / 'actor.onnx'
            self.onnx_sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            expected_export = {'format_version': 1, 'onnx_sha256': self.onnx_sha256}
            if (path_target or eth) and export.get('output_name') != 'action':
                raise ValueError(f'{self.protocol} requires a normalized-action export')
            if export.get('output_name') == 'action':
                self._onnx_input, self._onnx_output = 'obs', 'action'
                expected_export.update(
                    actor_sha256=self.sha256,
                    deployment_config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                    input_name=self._onnx_input, input_shape=[1, self.obs_dim], input_dtype='float32',
                    output_name=self._onnx_output, output_shape=[1, 1], output_dtype='float32',
                    output_semantics=config['output_semantics'],
                )
            else:
                self._onnx_input, self._onnx_output = 'observation', 'mean'
                expected_export.update(
                    source_actor_sha256=self.sha256, fixed_input_shape=[1, self.obs_dim],
                    input_name=self._onnx_input, mean_output_name=self._onnx_output,
                )
            if any(export.get(name) != value for name, value in expected_export.items()):
                raise ValueError('ONNX export/checkpoint provenance mismatch')
        if backend == 'tensorrt':
            manifest_path = self.model_dir / 'tensorrt_export.json'
            engine_path = self.model_dir / 'actor_fp32.plan'
            if not manifest_path.is_file() or not engine_path.is_file():
                raise ValueError('TensorRT engine and manifest must be built on the target Jetson')
            gpu = json.loads(manifest_path.read_text())
            self.engine_sha256 = hashlib.sha256(engine_path.read_bytes()).hexdigest()
            expected_gpu = {'format_version': 1, 'engine_sha256': self.engine_sha256}
            if self._onnx_output == 'action':
                expected_gpu.update(expected_export)
                expected_gpu['onnx_export_sha256'] = hashlib.sha256(export_bytes).hexdigest()
                device_key = 'target_device'
            else:
                expected_gpu.update(
                    source_actor_sha256=self.sha256,
                    source_onnx_sha256=self.onnx_sha256,
                    input_name=self._onnx_input, fixed_input_shape=[1, self.obs_dim],
                    mean_output_name=self._onnx_output,
                )
                device_key = 'device_model'
            if any(gpu.get(name) != value for name, value in expected_gpu.items()):
                raise ValueError('TensorRT engine provenance mismatch')
            from .tensorrt_backend import TensorRtActor
            self.gpu_actor = TensorRtActor(
                engine_path, gpu['tensorrt_version'], gpu['cuda_runtime_version'],
                gpu[device_key], input_name=self._onnx_input, output_name=self._onnx_output,
                observation_dim=self.obs_dim,
            )
        elif backend == 'onnx':
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(onnx_path), sess_options=options, providers=['CPUExecutionProvider'])
            inputs = [(v.name, v.shape, v.type) for v in self.session.get_inputs()]
            outputs = [(v.name, v.shape, v.type) for v in self.session.get_outputs()]
            if (inputs != [(self._onnx_input, [1, self.obs_dim], 'tensor(float)')]
                    or (self._onnx_output, [1, 1], 'tensor(float)') not in outputs):
                raise ValueError('ONNX model signature differs from training contract')
        elif backend == 'torch':
            import torch
            torch.set_num_threads(1)
            from .history_target.inference import ResidualPolicy
            self.actor = ResidualPolicy(self.model_dir, device='cpu')
            if not all(torch.isfinite(p).all() for p in self.actor.actor.parameters()):
                raise ValueError('non-finite actor weights')
        else:
            raise ValueError('model_backend must be tensorrt, onnx or torch')
        self.history = (eth_v2.StudentHistory() if eth else
                        ObservationHistory(self.window_len, path_target=path_target))
        try:
            self.act(np.zeros(self.obs_dim, dtype=np.float32))
        except Exception:
            self.close()
            raise
        self.history.reset()

    def reset(self):
        self.history.reset()

    def close(self):
        if self.gpu_actor is not None:
            self.gpu_actor.close()

    def observe(self, heading, preview, curvature, sent_command_rad,
                previous_residual_rad, speed, yaw_rate, base_command_rad, *, path_features=()):
        return self.history.step(
            heading_error_rad=heading, preview_error_m=preview,
            reference_curvature_per_m=curvature, sent_control_rad=sent_command_rad,
            previous_residual_rad=previous_residual_rad, speed_mps=speed,
            yaw_rate_radps=yaw_rate, base_command_rad=base_command_rad, path_features=path_features)

    def observe_sensor(self, packet, previous_sent_deg):
        return self.history.step(packet, previous_sent_deg)

    def act(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (self.obs_dim,) or not np.isfinite(obs).all():
            raise ValueError(f'expected finite normalized observation with shape ({self.obs_dim},)')
        if self.backend == 'tensorrt':
            value = self.gpu_actor.predict(obs)
            normalized = value if self._onnx_output == 'action' else float(np.tanh(value))
        elif self.backend == 'onnx':
            result = self.session.run(
                [self._onnx_output], {self._onnx_input: obs.reshape(1, self.obs_dim)})[0]
            if result.shape != (1, 1):
                raise ValueError('unexpected ONNX actor output shape')
            value = result[0, 0]
            normalized = float(value if self._onnx_output == 'action' else np.tanh(value))
        else:
            normalized = self.actor.predict(obs)
        if not math.isfinite(normalized) or abs(normalized) > 1.000001:
            raise ValueError('invalid normalized history-target output')
        return normalized * self.action_limit
