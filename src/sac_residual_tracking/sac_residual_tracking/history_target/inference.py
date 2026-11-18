"""Deterministic actor inference, independent of any vehicle or controller."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .networks import GaussianPolicy
from .observations import FEATURE_NAMES, FEATURE_SCALES


DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "history11_anchor_30k_r4"


class ResidualPolicy:
    """Return tanh(actor mean) in [-1, 1], without steering postprocessing."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL, device: str = "cpu"):
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "deployment_config.json").read_text(encoding="utf-8"))
        cfg = self.config
        if (cfg["format_version"] != 1 or cfg["policy_protocol"] != "history_target"
                or cfg["feature_names"] != list(FEATURE_NAMES)
                or cfg["feature_scales"] != list(FEATURE_SCALES)
                or cfg["feature_dim"] != 11 or cfg["window_len"] != 24
                or cfg["obs_dim"] != 264 or cfg["action_dim"] != 1
                or cfg["output_semantics"] != "normalized_residual_target"):
            raise ValueError("Unsupported deployment input/output protocol")
        weight_path = self.model_dir / "actor.pt"
        if hashlib.sha256(weight_path.read_bytes()).hexdigest() != cfg["actor_sha256"]:
            raise ValueError("Actor checksum differs from deployment_config.json")
        self.device = torch.device(device)
        self.actor = GaussianPolicy(
            obs_dim=cfg["obs_dim"], action_dim=cfg["action_dim"],
            hidden_dim=cfg["hidden_dim"], action_limit=1.,
            feature_dim=cfg["feature_dim"], backbone_type=cfg["backbone_type"],
            gru_layers=cfg["gru_layers"], gru_dropout=cfg["gru_dropout"],
        )
        self.actor.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True), strict=True)
        self.actor.to(self.device).eval().requires_grad_(False)
        self.obs_dim = cfg["obs_dim"]
        self.window_len = cfg["window_len"]

    def predict(self, observation: np.ndarray) -> float:
        """Accept one normalized flat history of shape (264,), without rescaling."""
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (self.obs_dim,) or not np.isfinite(obs).all():
            raise ValueError(f"Expected finite normalized observation with shape ({self.obs_dim},)")
        with torch.inference_mode():
            mean, _ = self.actor(torch.as_tensor(obs, device=self.device).unsqueeze(0))
            action = float(mean.tanh().item())
        if not np.isfinite(action):
            raise ValueError("Non-finite policy output")
        return action
