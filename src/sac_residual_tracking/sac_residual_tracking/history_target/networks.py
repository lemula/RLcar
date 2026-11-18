"""Actor architecture extracted unchanged from rrl_car; training utilities omitted."""
from __future__ import annotations

import math
import torch
from torch import nn
from .TCM import TemporalMemoryResidualBlock

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0

def reshape_sequence(obs: torch.Tensor, feature_dim: int) -> torch.Tensor:
    if obs.dim() != 2:
        raise ValueError(f"Expected obs to have shape [batch, obs_dim], got {tuple(obs.shape)}")
    if obs.shape[-1] % feature_dim != 0:
        raise ValueError(f"obs_dim={obs.shape[-1]} is not divisible by feature_dim={feature_dim}")
    seq_len = obs.shape[-1] // feature_dim
    return obs.reshape(obs.shape[0], seq_len, feature_dim)

class GRUBackbone(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x, _ = self.gru(x)
        return self.output_proj(x[:, -1, :])

class TCMBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        rnn_type: str = "gru",
        rnn_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                TemporalMemoryResidualBlock(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    rnn_type=rnn_type,
                    rnn_layers=rnn_layers,
                    dropout=dropout,
                )
                for dilation in dilations
            ]
        )
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.output_proj(x[:, -1, :])

def build_backbone(backbone_type: str, input_dim: int, hidden_dim: int, gru_layers: int = 1, gru_dropout: float = 0.0) -> nn.Module:
    backbone_type = backbone_type.lower()
    if backbone_type == "gru":
        return GRUBackbone(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=gru_layers, dropout=gru_dropout)
    if backbone_type == "tcm":
        return TCMBackbone(input_dim=input_dim, hidden_dim=hidden_dim, rnn_layers=gru_layers, dropout=gru_dropout)
    raise ValueError(f"Unsupported backbone_type: {backbone_type}")

class GaussianPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int,
        action_limit: float,
        feature_dim: int = 7,
        backbone_type: str = "gru",
        gru_layers: int = 1,
        gru_dropout: float = 0.0,
    ):
        super().__init__()
        if feature_dim <= 0 or obs_dim <= 0 or obs_dim % feature_dim:
            raise ValueError("obs_dim must be a positive multiple of feature_dim")
        self.feature_dim = feature_dim
        self.backbone = build_backbone(backbone_type=backbone_type, input_dim=feature_dim, hidden_dim=hidden_dim,
                                       gru_layers=gru_layers, gru_dropout=gru_dropout)
        self.mean_layer = nn.Linear(hidden_dim, action_dim)
        self.log_std_layer = nn.Linear(hidden_dim, action_dim)
        if not math.isfinite(action_limit) or action_limit <= 0.0:
            raise ValueError("action_limit must be finite and positive")
        self.action_limit = float(action_limit)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq = reshape_sequence(obs, self.feature_dim)
        x = self.backbone(seq)
        mean = self.mean_layer(x)
        log_std = self.log_std_layer(x).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

