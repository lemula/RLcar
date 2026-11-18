"""Validated 11 x 24 history-target Actor with explicit inference backends."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .history_target.observations import FEATURE_NAMES, FEATURE_SCALES, ObservationHistory


class HistoryTargetPolicy:
    def __init__(self, model_dir, period, preview_distance, total_limit_deg,
                 deployment_limit_deg, deployment_step_deg, backend='tensorrt'):
        self.model_dir = Path(model_dir).expanduser().resolve()
        config = json.loads((self.model_dir / 'deployment_config.json').read_text())
        if (config['format_version'] != 1 or config['policy_protocol'] != 'history_target'
                or config['feature_names'] != list(FEATURE_NAMES)
                or config['feature_scales'] != list(FEATURE_SCALES)
                or config['feature_dim'] != 11 or config['window_len'] != 24
                or config['obs_dim'] != 264 or config['action_dim'] != 1
                or config['output_semantics'] != 'normalized_residual_target'
                or config['output_range'] != [-1.0, 1.0]):
            raise ValueError('unsupported history-target input/output contract')
        if not math.isclose(float(config['sample_time_s']), period, rel_tol=1e-6):
            raise ValueError('model sample time differs from controller period')
        if not math.isclose(preview_distance, 0.5, rel_tol=1e-6):
            raise ValueError('history-target actor was trained with 0.5 m preview')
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
            export = json.loads((self.model_dir / 'onnx_export.json').read_text())
            onnx_path = self.model_dir / 'actor.onnx'
            if (export['format_version'] != 1 or export['source_actor_sha256'] != self.sha256
                    or export['fixed_input_shape'] != [1, 264]
                    or export['input_name'] != 'observation'
                    or export['mean_output_name'] != 'mean'
                    or hashlib.sha256(onnx_path.read_bytes()).hexdigest() != export['onnx_sha256']):
                raise ValueError('ONNX export/checkpoint provenance mismatch')
            self.onnx_sha256 = export['onnx_sha256']
        if backend == 'tensorrt':
            gpu = json.loads((self.model_dir / 'tensorrt_export.json').read_text())
            engine_path = self.model_dir / 'actor_fp32.plan'
            if (gpu['format_version'] != 1 or gpu['source_actor_sha256'] != self.sha256
                    or gpu['source_onnx_sha256'] != self.onnx_sha256
                    or gpu['fixed_input_shape'] != [1, 264]
                    or gpu['input_name'] != 'observation'
                    or gpu['mean_output_name'] != 'mean'
                    or hashlib.sha256(engine_path.read_bytes()).hexdigest() != gpu['engine_sha256']):
                raise ValueError('TensorRT engine provenance mismatch')
            from .tensorrt_backend import TensorRtActor
            self.gpu_actor = TensorRtActor(
                engine_path, gpu['tensorrt_version'], gpu['cuda_runtime_version'],
                gpu['device_model'])
            self.engine_sha256 = gpu['engine_sha256']
        elif backend == 'onnx':
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(onnx_path), sess_options=options, providers=['CPUExecutionProvider'])
            if (len(self.session.get_inputs()) != 1
                    or self.session.get_inputs()[0].name != 'observation'
                    or self.session.get_inputs()[0].shape != [1, 264]
                    or 'mean' not in [value.name for value in self.session.get_outputs()]):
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
        self.history = ObservationHistory(24)
        self.feature_names = list(FEATURE_NAMES)
        self.window_len = 24
        self.obs_dim = 264
        try:
            self.act(self.history.step(
                heading_error_rad=0., preview_error_m=0., reference_curvature_per_m=0.,
                sent_control_rad=0., previous_residual_rad=0., speed_mps=0.,
                yaw_rate_radps=0., base_command_rad=0.))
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
                previous_residual_rad, speed, yaw_rate, base_command_rad):
        return self.history.step(
            heading_error_rad=heading, preview_error_m=preview,
            reference_curvature_per_m=curvature, sent_control_rad=sent_command_rad,
            previous_residual_rad=previous_residual_rad, speed_mps=speed,
            yaw_rate_radps=yaw_rate, base_command_rad=base_command_rad)

    def act(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (264,) or not np.isfinite(obs).all():
            raise ValueError('expected finite normalized observation with shape (264,)')
        if self.backend == 'tensorrt':
            normalized = float(np.tanh(self.gpu_actor.predict_mean(obs)))
        elif self.backend == 'onnx':
            mean = self.session.run(['mean'], {'observation': obs.reshape(1, 264)})[0]
            if mean.shape != (1, 1):
                raise ValueError('unexpected ONNX actor output shape')
            normalized = float(np.tanh(mean[0, 0]))
        else:
            normalized = self.actor.predict(obs)
        if not math.isfinite(normalized) or abs(normalized) > 1.000001:
            raise ValueError('invalid normalized history-target output')
        return normalized * self.action_limit
