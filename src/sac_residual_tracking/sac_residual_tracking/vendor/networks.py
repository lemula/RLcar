from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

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
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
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


def build_backbone(backbone_type: str, input_dim: int, hidden_dim: int) -> nn.Module:
    backbone_type = backbone_type.lower()
    if backbone_type == "gru":
        return GRUBackbone(input_dim=input_dim, hidden_dim=hidden_dim)
    if backbone_type == "tcm":
        return TCMBackbone(input_dim=input_dim, hidden_dim=hidden_dim)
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
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.backbone = build_backbone(backbone_type=backbone_type, input_dim=feature_dim, hidden_dim=hidden_dim)
        self.mean_layer = nn.Linear(hidden_dim, action_dim)
        self.log_std_layer = nn.Linear(hidden_dim, action_dim)
        self.action_limit = float(action_limit)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq = reshape_sequence(obs, self.feature_dim)
        x = self.backbone(seq)
        mean = self.mean_layer(x)
        log_std = self.log_std_layer(x).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        normal = Normal(mean, std)
        raw_action = normal.rsample()
        squashed_action = torch.tanh(raw_action)
        action = squashed_action * self.action_limit

        log_prob = normal.log_prob(raw_action)
        log_prob -= torch.log(1.0 - squashed_action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        mean_action = torch.tanh(mean) * self.action_limit
        return action, log_prob, mean_action


class DeterministicPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int,
        action_limit: float,
        feature_dim: int = 7,
        backbone_type: str = "gru",
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.backbone = build_backbone(backbone_type=backbone_type, input_dim=feature_dim, hidden_dim=hidden_dim)
        self.head = nn.Linear(hidden_dim, action_dim)
        self.action_limit = float(action_limit)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        seq = reshape_sequence(obs, self.feature_dim)
        x = self.backbone(seq)
        return torch.tanh(self.head(x)) * self.action_limit


class QNetwork(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int,
        feature_dim: int = 7,
        backbone_type: str = "gru",
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.action_dim = action_dim
        self.backbone = build_backbone(
            backbone_type=backbone_type,
            input_dim=feature_dim + action_dim,
            hidden_dim=hidden_dim,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        seq = reshape_sequence(obs, self.feature_dim)
        action_seq = action.unsqueeze(1).expand(-1, seq.shape[1], -1)
        q_input = torch.cat([seq, action_seq], dim=-1)
        return self.head(self.backbone(q_input))


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.mul_(1.0 - tau).add_(source_param.data, alpha=tau)


def init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.xavier_uniform_(module.weight, gain=1.0)
        nn.init.constant_(module.bias, 0.0)
