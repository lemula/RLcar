"""PPO teacher and supervised causal TCN-GRU distillation."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .protocol import DELTA_LIMIT, LATENT, OBS, PRIV, WINDOW
from .ref.ts_objectives import clipped_surrogate, history_encoder_loss


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs))


# Train the critic in units of 100 reward points; GAE still uses raw rewards.
VALUE_SCALE = 100.


class Teacher(nn.Module):
    def __init__(self, log_std=-3.2):
        super().__init__()
        self.encoder = mlp(PRIV, LATENT)
        self.actor = mlp(OBS+LATENT, 1)
        self.critic = mlp(OBS+PRIV, 1)
        self.log_std = nn.Parameter(torch.tensor(float(log_std)))
        # Start at zero increment, including for a nonzero longitudinal speed.
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, current, privileged):
        latent = self.encoder(privileged)
        mean = self.actor(torch.cat((current, latent), dim=1)).squeeze(-1)
        return mean, latent

    def value(self, current, privileged):
        return VALUE_SCALE*self.critic(torch.cat((current, privileged), dim=1)).squeeze(-1)

    def optimizer(self, actor_lr, critic_lr):
        policy = [*self.encoder.parameters(), *self.actor.parameters(), self.log_std]
        return torch.optim.Adam([dict(params=policy, lr=actor_lr, name='policy'),
                                 dict(params=self.critic.parameters(), lr=critic_lr, name='critic')])

    def distribution(self, mean):
        return Normal(mean, self.log_std.clamp(-4., 0.).exp())


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.dilations = (1, 2, 4)
        self.convs = nn.ModuleList(nn.Conv1d(OBS if i == 0 else 64, 64, 3, dilation=d)
                                   for i, d in enumerate(self.dilations))
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.encoder = nn.Linear(64, LATENT)
        self.actor = mlp(OBS+LATENT, 1)

    def forward(self, delayed):
        if delayed.ndim != 3 or delayed.shape[1:] != (WINDOW, OBS):
            raise ValueError(f'Expected student input (batch, {WINDOW}, {OBS})')
        seq = delayed[:, :-1].transpose(1, 2)
        for layer, dilation in zip(self.convs, self.dilations):
            seq = F.relu(layer(F.pad(seq, (2*dilation, 0))))
        _, hidden = self.gru(seq.transpose(1, 2))
        latent = self.encoder(hidden[-1])
        mean = self.actor(torch.cat((delayed[:, -1], latent), dim=1)).squeeze(-1)
        return mean, latent


def batched(arrays, device='cpu'):
    return tuple(torch.as_tensor(np.asarray(x), device=device).unsqueeze(0) for x in arrays)


@torch.inference_mode()
def deterministic(model, obs):
    device = next(model.parameters()).device
    inputs = obs[:1] if isinstance(model, Student) else obs[1:]
    mean, latent = model(*batched(inputs, device))
    return DELTA_LIMIT*float(mean.tanh().item()), latent[0].cpu().numpy().copy()


def gae(rewards, values, next_values, terminals, timeouts, gamma=.99, lam=.95):
    # Bootstrap timeouts from their last observation, but never continue into a reset.
    errors = rewards+gamma*next_values*(~terminals)-values
    adv = np.zeros_like(errors)
    carry = 0.
    for i in range(len(adv)-1, -1, -1):
        carry = errors[i]+gamma*lam*carry*(not (terminals[i] or timeouts[i]))
        adv[i] = carry
    return adv, adv+values


def optimizer_step(optimizer, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite optimization loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norms = {}
    for group in optimizer.param_groups:
        norm = nn.utils.clip_grad_norm_(group['params'], .5, error_if_nonfinite=True)
        norms[group.get('name', 'student')] = float(norm)
    optimizer.step()
    return norms


def ppo_update(model, optimizer, data, device, rng, epochs=4, batch=256, anchor=None, anchor_weight=0.):
    current, privileged, raw, old_logp, adv, returns = [torch.as_tensor(x, device=device) for x in data]
    if anchor_weight:
        if anchor is None:
            raise ValueError('An anchor policy is required for imitation regularization')
        with torch.no_grad():
            reference, _ = anchor(current, privileged)
            anchor_std = anchor.distribution(reference).scale
    adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    metrics = []
    for _ in range(epochs):
        order = rng.permutation(len(raw))
        for start in range(0, len(raw), batch):
            j = order[start:start+batch]
            mean, _ = model(current[j], privileged[j])
            dist = model.distribution(mean)
            # The fixed tanh transform cancels in the old/new log-probability ratio.
            ratio = (dist.log_prob(raw[j])-old_logp[j]).exp()
            policy = clipped_surrogate(ratio, adv[j])
            value = F.mse_loss(model.value(current[j], privileged[j])/VALUE_SCALE, returns[j]/VALUE_SCALE)
            # KL(current || frozen warm start), evaluated on the current rollout only.
            if anchor_weight:
                std = anchor_std[j]
                kl = (torch.log(std/dist.scale) +
                      (dist.variance+(mean-reference[j]).square())/(2.*std.square())-.5).mean()
            else:
                kl = policy.new_zeros(())
            loss = policy+.5*value-.001*dist.entropy().mean()+anchor_weight*kl
            norms = optimizer_step(optimizer, loss)
            metrics.append((float(policy.detach()), float(value.detach()), norms['policy'], norms['critic'], float(kl.detach())))
    keys = ('policy_loss', 'scaled_value_loss', 'policy_grad_norm', 'critic_grad_norm', 'anchor_kl')
    return dict(zip(keys, np.mean(metrics, axis=0).tolist()))


def distill(model, optimizer, histories, actions, targets, device, rng, latent_weight, epochs=5, batch=256):
    latent_scale = torch.as_tensor(targets.std(axis=0).clip(.1), device=device)
    metrics = []
    for _ in range(epochs):
        order = rng.permutation(len(actions))
        for start in range(0, len(actions), batch):
            j = order[start:start+batch]
            h, a, z = (torch.as_tensor(x[j], device=device) for x in (histories, actions, targets))
            mean, latent = model(h)
            action_loss = F.mse_loss(mean.tanh(), a/DELTA_LIMIT)
            latent_loss = history_encoder_loss(latent, z, latent_scale)
            loss = action_loss+latent_weight*latent_loss
            optimizer_step(optimizer, loss)
            metrics.append((len(j), float(action_loss.detach()), float(latent_loss.detach()), float(loss.detach())))
    sizes, *values = np.asarray(metrics).T
    return dict(zip(('action_loss', 'latent_loss', 'total_loss'), np.average(values, axis=1, weights=sizes).tolist()))
