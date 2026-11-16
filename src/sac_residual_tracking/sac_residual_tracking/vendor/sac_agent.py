from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from .config import SacConfig
from .networks import GaussianPolicy, QNetwork, init_weights, soft_update


class SacAgent:
    def __init__(self, obs_dim: int, action_dim: int, action_limit: float, config: SacConfig, device: str):
        self.config = config
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.target_entropy = -float(action_dim) if config.target_entropy is None else float(config.target_entropy)

        self.actor = GaussianPolicy(
            obs_dim,
            action_dim,
            config.hidden_dim,
            action_limit,
            backbone_type=config.backbone_type,
        ).to(self.device)
        self.critic1 = QNetwork(obs_dim, action_dim, config.hidden_dim, backbone_type=config.backbone_type).to(self.device)
        self.critic2 = QNetwork(obs_dim, action_dim, config.hidden_dim, backbone_type=config.backbone_type).to(self.device)
        self.target_critic1 = copy.deepcopy(self.critic1).to(self.device)
        self.target_critic2 = copy.deepcopy(self.critic2).to(self.device)

        self.actor.apply(init_weights)
        self.critic1.apply(init_weights)
        self.critic2.apply(init_weights)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_optim = Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic1_optim = Adam(self.critic1.parameters(), lr=config.critic_lr)
        self.critic2_optim = Adam(self.critic2.parameters(), lr=config.critic_lr)

        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optim = Adam([self.log_alpha], lr=config.alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                _, _, action = self.actor.sample(obs_tensor)
            else:
                action, _, _ = self.actor.sample(obs_tensor)
        return action.squeeze(0).cpu().numpy()

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor.sample(next_obs)
            next_q1 = self.target_critic1(next_obs, next_actions)
            next_q2 = self.target_critic2(next_obs, next_actions)
            next_q = torch.min(next_q1, next_q2) - self.alpha.detach() * next_log_prob
            target_q = rewards + (1.0 - dones) * self.config.gamma * next_q

        q1 = self.critic1(obs, actions)
        q2 = self.critic2(obs, actions)
        critic1_loss = nn.functional.mse_loss(q1, target_q)
        critic2_loss = nn.functional.mse_loss(q2, target_q)

        self.critic1_optim.zero_grad(set_to_none=True)
        critic1_loss.backward()
        self.critic1_optim.step()

        self.critic2_optim.zero_grad(set_to_none=True)
        critic2_loss.backward()
        self.critic2_optim.step()

        new_actions, log_prob, _ = self.actor.sample(obs)
        q1_pi = self.critic1(obs, new_actions)
        q2_pi = self.critic2(obs, new_actions)
        actor_loss = (self.alpha.detach() * log_prob - torch.min(q1_pi, q2_pi)).mean()

        self.actor_optim.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optim.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optim.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optim.step()

        soft_update(self.target_critic1, self.critic1, self.config.tau)
        soft_update(self.target_critic2, self.critic2, self.config.tau)

        return {
            "critic1_loss": float(critic1_loss.item()),
            "critic2_loss": float(critic2_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "alpha": float(self.alpha.item()),
            "q1_mean": float(q1.mean().item()),
            "reward_mean": float(rewards.mean().item()),
        }

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "backbone_type": self.config.backbone_type,
        }
