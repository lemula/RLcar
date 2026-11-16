from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from residual_RL.config import DdpgConfig
from residual_RL.networks import DeterministicPolicy, QNetwork, init_weights, soft_update


class DDPGAgent:
    def __init__(self, obs_dim: int, action_dim: int, action_limit: float, config: DdpgConfig, device: str):
        self.config = config
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.action_limit = float(action_limit)

        self.actor = DeterministicPolicy(
            obs_dim,
            action_dim,
            config.hidden_dim,
            action_limit,
            backbone_type=config.backbone_type,
        ).to(self.device)
        self.critic = QNetwork(obs_dim, action_dim, config.hidden_dim, backbone_type=config.backbone_type).to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)

        self.actor.apply(init_weights)
        self.critic.apply(init_weights)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_optim = Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optim = Adam(self.critic.parameters(), lr=config.critic_lr)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(obs_tensor).squeeze(0).cpu().numpy()
        if not deterministic and self.config.exploration_noise > 0.0:
            noise = np.random.normal(0.0, self.config.exploration_noise, size=self.action_dim).astype(np.float32)
            action = action + noise
        return np.clip(action, -self.action_limit, self.action_limit)

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            next_actions = self.target_actor(next_obs)
            next_q = self.target_critic(next_obs, next_actions)
            target_q = rewards + (1.0 - dones) * self.config.gamma * next_q

        q = self.critic(obs, actions)
        critic_loss = nn.functional.mse_loss(q, target_q)

        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optim.step()

        actor_actions = self.actor(obs)
        actor_loss = -self.critic(obs, actor_actions).mean()

        self.actor_optim.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optim.step()

        soft_update(self.target_actor, self.actor, self.config.tau)
        soft_update(self.target_critic, self.critic, self.config.tau)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "q_mean": float(q.mean().item()),
            "reward_mean": float(rewards.mean().item()),
        }

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "backbone_type": self.config.backbone_type,
        }
