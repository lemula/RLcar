# Steering-increment PPO teacher and TCN-GRU student

Run from `D:\Database\teacher_car` using Python 3.10 or newer and the packages in `requirements.txt`. All project code is local to `eth`: it does not import code from `py_car`, the original LeggedGym checkout, or the parent `teacher_car` modules.

| Local module | Contents |
| --- | --- |
| `protocol.py`, `carsim.py` | Timing, observations, reward, steering, and vehicle environment |
| `learning.py`, `cli.py` | PPO teacher, TCN-GRU student, DAgger, and evaluation |
| `ref/` | PPO clipping and encoder loss ported from LeggedGym-Ex `rsl_rl`; includes provenance and license notices |
| `plant/` | Nine-output CarSim Python bridge, C-Class templates and track files |

The installed CarSim 2020.0 solver, its license and installation data are still external. The bundled template points to `D:\Caisim2020` and `D:\carsimdata`; on another installation supply a template with the correct paths via `--simfile`. Each run writes a private SIM/PAR copy and never changes the template. The v2 format rejects v1 and residual checkpoints; keep old evaluations separate.

## Recorded simulation experiment

For the delay-compensated demonstrator, teacher imitation and PPO, TCN-GRU distillation, multistep refinement, student PPO, audit and evaluation commands, see [EXPERIMENT_20261212.md](EXPERIMENT_20261212.md). These stages use the same v2 observation and action contract. Only the critic sees privileged state during student PPO. Use `python -B -m unittest eth.test_eth eth.test_training` for the complete solver-free test suite. The optional report plots require Matplotlib 3.6 or newer and a Chinese font (Microsoft YaHei on this machine).

## Timing and action

- Every 50 ms, both actors receive the same 14 normalized measurements and a 16-D latent. The measurements are lateral error (m), rate (m/s), heading error (rad), rate (rad/s), sideslip (rad), yaw rate (rad/s), measured speed (m/s), wheel feedback (deg), previous locally sent angle (deg), then curvature (1/m) at 0, 0.25, 0.5, 0.75 and 1 s ahead. Preview uses measured speed and interpolates the reference by station, holding endpoint curvature beyond the path. Rates use successive physical samples, wrapped heading difference and zero on reset.
- All measurements including preview age together except the locally sent command. Student TCN-GRU encodes the 15 preceding decision frames (oldest first, reset hidden state per window); its current frame bypasses the encoder. The student actor is initialized from the teacher actor, then trained with the student encoder.
- Teacher MLP encodes 29 privileged values: undelayed first eight features, five undelayed curvature samples, 15 sent commands newest first (zero padded), actuator delay in steps. No explicit sensor age or future delay. Critic uses current delayed frame plus these 29 inputs. Manifest records field order and divisors.
- Policy output is a steering increment (degrees at the front wheels), not a PID residual. Clamp the increment to +/-5 deg, accumulate it into the previous sent command, and clamp that command to +/-30 deg. The accumulated command enters the actuator-delay queue. Varying actuator delay may cause commands to be held or skipped, so the increment limit applies to **sent** commands. The longitudinal target remains the fixed CarSim `IMP_SPEED` reference; neither policy commands longitudinal actuation.

## Teacher reward and student objectives

Reward uses true post-step errors and rates, and the actual sent increment after both clamps. Each term below is multiplied by its configurable JSON weight (`--weights`). Angular errors/rates are in radians, steering increments in degrees. Defaults are unvalidated.

| Key | Quantity | Weight |
| --- | --- | ---: |
| wy | exp(-(ey / 0.3 m)^2) | 1.5 |
| wpsi | exp(-(heading / 5 deg)^2) | 0.8 |
| wy_rate | -(ey_rate / 1 m/s)^2 | 0.1 |
| wpsi_rate | -(heading_rate / 20 deg/s)^2 | 0.05 |
| wincrement | -(sent_delta / 1 deg)^2 | 0.05 |
| ws | clip(ds / (v_ref * dt), -1, 1) | 0.3 |
| we | abs(ey_before) - abs(ey_after) | 0.5 |
| success | segment or route finish | 30 |
| failure | -1 on tracking loss (>6 m or >60 deg) | 30 |

Timeout is a truncation. No speed or absolute steering penalty. PPO initializes the final policy layer at zero and log std at -3.2 (override with `--log-std` for a fresh teacher). This does not guarantee equilibrium after optimization. Policy and critic use separate Adam parameter groups, learning rates (`--lr`, `--critic-lr`) and norm clipping at 0.5. Logged norms are pre-clip. Critic loss uses predictions and targets divided by 100, GAE uses raw reward units. Student objective is MSE on the same-tick requested increment divided by 5 deg plus `--latent-weight` (default 0.1) times standardized latent MSE. DAgger rolls in the student after teacher bootstrap; teacher labels stay frozen.

## Manual curriculum

| --stage | Scenes | km/h | Delay ranges in protocol order |
| --- | --- | --- | --- |
| 1 | 0 (straight), 1, 2 | 25 | 0000 |
| 2 | 1-3 | 25, 36 | 0000 |
| 3 | 1-4 | 25, 36 | first 3 |
| 4 | 1-6 | 25, 36 | first 5 |
| 5 | 1-6 | 25, 36 | all 6 |

Training samples 100/200/300 m segments, randomized starts and independent symmetric lateral and heading perturbations. Evaluation always uses complete routes from the start, without perturbations. Promote manually only after checking straight tracking, recovery and full route results. Use `--teacher` on a subsequent teacher stage to initialize from a verified v2 model (including learned exploration, fresh optimizer and step counter). No automatic chaining.

## Commands

Use a new output directory per run. Teacher training defaults to stage 1 and requires explicit steps. Without a stage, distillation uses scenes 1-6 and evaluation 1-7, at both speeds with all delays. Scene 7 is evaluation only. With a stage, `--scenes` and `--speeds` can narrow the selected set. Commands below are examples, not an automated sequence. Full unit tests include synthetic optimizer updates.

```powershell
python -B -m unittest eth.test_eth -v
python -B -m eth.cli probe --scenes 1 2 3 --output outputs/eth_io_probe
python -B -m eth.cli train-teacher --stage 1 --steps 20000 --output outputs/eth_teacher
python -B -m eth.cli evaluate --stage 1 --teacher outputs/eth_teacher/final_model.pt --output outputs/eth_teacher_eval
python -B -m eth.cli train-teacher --stage 2 --teacher outputs/eth_teacher/final_model.pt --steps 30000 --output outputs/eth_teacher2
# After validating stages 2-5:
python -B -m eth.cli distill --teacher outputs/eth_teacher5/final_model.pt --output outputs/eth_student
python -B -m eth.cli evaluate --teacher outputs/eth_teacher5/final_model.pt --student outputs/eth_student/final_model.pt --output outputs/eth_pair_eval
```

The probe uses scripted steering for 24 ticks per combination of scene, speed, and delay (`0000` and `8989`) and does not train. The training command above is an example, not a prescribed budget. The evaluation `summary.csv` reports completion, distance, tracking errors, and shared-distance RMSE. Per-run `trace.csv` includes requested, sent and applied steering, sensor feedback, delays, and reward components.
