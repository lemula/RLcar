"""Strict, actor-only deterministic inference; no CarSim or online learning."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np


class SacPolicy:
    def __init__(self, checkpoint, config_path, period):
        if not checkpoint or not config_path:
            raise ValueError('SAC requires checkpoint_path and training_config_path')
        self.config = json.loads(Path(config_path).read_text())
        env, sac = self.config['carsim_env'], self.config['sac']
        if not env.get('use_pid_base', False):
            raise ValueError('training use_pid_base must be true for PID compensation')
        if (env['feature_dim'], env['window_len'], env['obs_dim'], env['action_dim']) != (7, 8, 56, 1):
            raise ValueError('expected 7 features x 8 frames, one action')
        if not math.isclose(float(env['sample_time']), period, rel_tol=1e-6):
            raise ValueError('control_rate differs from training sample_time')
        self.action_limit = float(env['residual_limit'])
        self.step_limit = float(env['residual_rate_limit'])
        if not all(math.isfinite(v) and v > 0 for v in (self.action_limit, self.step_limit)):
            raise ValueError('invalid training residual limits')
        if sac['backbone_type'] not in {'gru', 'tcm'}:
            raise ValueError('unsupported SAC backbone')
        import torch
        from .vendor.networks import GaussianPolicy
        self.torch = torch
        torch.set_num_threads(1)
        self.actor = GaussianPolicy(56, 1, int(sac['hidden_dim']),
                                    self.action_limit, backbone_type=sac['backbone_type'])
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved.get('backbone_type') != sac['backbone_type']:
            raise ValueError('checkpoint/config backbone mismatch')
        self.actor.load_state_dict(saved['actor'], strict=True)
        if not all(torch.isfinite(p).all() for p in self.actor.parameters()):
            raise ValueError('non-finite checkpoint weights')
        self.actor.eval()
        self.sha256 = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        self.act(np.zeros(56, dtype=np.float32))  # Warm up before the control timer.

    def act(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (56,) or not np.isfinite(obs).all():
            raise ValueError('invalid SAC observation')
        with self.torch.inference_mode():
            mean, _ = self.actor(self.torch.from_numpy(obs).unsqueeze(0))
            action = self.torch.tanh(mean)*self.action_limit
        result = float(action.item())
        if not math.isfinite(result):
            raise ValueError('non-finite SAC action')
        return result
