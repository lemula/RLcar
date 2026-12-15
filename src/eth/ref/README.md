# Reference code used by the vehicle trainer

`ts_objectives.py` is a local port from LeggedGym-Ex 0.4.0, originally in
`teacher_car/ref/LeggedGym-Ex-0.4.0/LeggedGym-Ex-0.4.0/rsl_rl`:

| Local function | Upstream source | Vehicle-specific changes |
| --- | --- | --- |
| `clipped_surrogate` | `algorithms/ppo.py`, `PPO._compute_surrogate_loss` | Keep only clipped PPO and consume 1-D batch tensors. |
| `history_encoder_loss` | `algorithms/ppo_ts.py`, `PPO_TS._compute_encoder_loss` | Use stored teacher latents from the same decision tick and scale by each latent's standard deviation. No padded-rollout mask. |

`modules/actor_critic_ts.py` was consulted for the privileged/history encoder
split. Its robot actor, trajectory storage and runner are not runtime
dependencies. The vehicle code retains a separate PPO teacher and a frozen
teacher during student training, plus the TCN-GRU and action imitation not
provided by the upstream encoder objective.

Redistribution notices: [LeggedGym-Ex](LICENSE) and [PPO source](LICENSE-PPO).
