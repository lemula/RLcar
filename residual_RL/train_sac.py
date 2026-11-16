from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from residual_RL.config import TrainConfig
from residual_RL.envs.carsim_residual_env import CarSimResidualEnv
from residual_RL.replay_buffer import ReplayBuffer
from residual_RL.sac_agent import SacAgent


def resolve_device(device: str) -> str:
    requested = device.strip().lower()
    if requested == "cuda" and not torch.cuda.is_available():
        print(json.dumps({"device_warning": "CUDA unavailable, falling back to CPU"}, ensure_ascii=False))
        return "cpu"
    return device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(agent: SacAgent, cfg: TrainConfig, episodes: int, seed: int) -> dict[str, float]:
    returns = []
    lengths = []
    env = make_env(cfg)
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            done = False
            total_reward = 0.0
            length = 0
            while not done:
                action = agent.act(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                length += 1
                done = terminated or truncated
            returns.append(total_reward)
            lengths.append(length)
    finally:
        if hasattr(env, "close"):
            env.close()
    return {
        "eval_return_mean": float(np.mean(returns)),
        "eval_return_std": float(np.std(returns)),
        "eval_length_mean": float(np.mean(lengths)),
    }


def make_env(cfg: TrainConfig):
    if cfg.env_name != "carsim":
        raise ValueError(f"Unsupported env_name: {cfg.env_name}")
    return CarSimResidualEnv(cfg.carsim_env)


def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train a SAC residual controller on the CarSim environment.")
    parser.add_argument("--total-steps", type=int, default=defaults.total_steps)
    parser.add_argument("--seed", type=int, default=defaults.carsim_env.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--output-dir", default=str(defaults.output_dir))
    parser.add_argument("--run-name", default=defaults.run_name)
    parser.add_argument("--env", choices=("carsim",), default=defaults.env_name)
    parser.add_argument("--eval-episodes", type=int, default=defaults.eval_episodes)
    parser.add_argument("--eval-interval", type=int, default=defaults.eval_interval)
    parser.add_argument("--log-interval", type=int, default=defaults.log_interval)
    parser.add_argument("--backbone", choices=("gru", "tcm"), default=defaults.sac.backbone_type)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--carsim-scene-id", type=int, default=defaults.carsim_env.scene_id)
    parser.add_argument("--carsim-scene-ids", default=",".join(str(item) for item in defaults.carsim_env.scene_id_choices))
    parser.add_argument("--carsim-sim-time", type=float, default=defaults.carsim_env.sim_time)
    parser.add_argument("--carsim-max-steps", type=int, default=defaults.carsim_env.max_steps)
    parser.add_argument("--carsim-target-speed", type=float, default=defaults.carsim_env.target_speed)
    parser.add_argument("--carsim-delay", default="6,6,6,6")
    parser.add_argument(
        "--carsim-delay-options",
        default=";".join(",".join(str(v) for v in item) for item in defaults.carsim_env.delay_choices),
    )
    return parser.parse_args()


def parse_delay_tuple(delay_text: str) -> tuple[int, int, int, int]:
    parts = [item.strip() for item in delay_text.split(",") if item.strip()]
    if len(parts) != 4:
        raise ValueError("carsim-delay must contain four comma-separated integers: ho1,ho2,hi1,hi2")
    return tuple(int(item) for item in parts)


def parse_scene_ids(scene_text: str) -> tuple[int, ...]:
    parts = [item.strip() for item in scene_text.split(",") if item.strip()]
    if not parts:
        raise ValueError("carsim-scene-ids must contain at least one scene id")
    return tuple(int(item) for item in parts)


def parse_delay_options(delay_text: str) -> tuple[tuple[int, int, int, int], ...]:
    options = [item.strip() for item in delay_text.split(";") if item.strip()]
    if not options:
        raise ValueError("carsim-delay-options must contain at least one delay tuple")
    return tuple(parse_delay_tuple(item) for item in options)


def main() -> None:
    args = parse_args()
    cfg = TrainConfig()
    cfg.total_steps = args.total_steps
    cfg.device = resolve_device(args.device)
    cfg.output_dir = Path(args.output_dir)
    cfg.run_name = args.run_name
    cfg.carsim_env.seed = args.seed
    cfg.env_name = args.env
    cfg.eval_episodes = args.eval_episodes
    cfg.eval_interval = args.eval_interval
    cfg.log_interval = args.log_interval
    cfg.sac.backbone_type = args.backbone
    cfg.carsim_env.scene_id = args.carsim_scene_id
    cfg.carsim_env.scene_id_choices = parse_scene_ids(args.carsim_scene_ids)
    cfg.carsim_env.sim_time = args.carsim_sim_time
    cfg.carsim_env.max_steps = args.carsim_max_steps
    cfg.carsim_env.target_speed = args.carsim_target_speed
    cfg.carsim_env.near_zero_delay = parse_delay_tuple(args.carsim_delay)
    cfg.carsim_env.delay_choices = parse_delay_options(args.carsim_delay_options)

    set_seed(cfg.carsim_env.seed)
    env = make_env(cfg)
    agent = SacAgent(
        obs_dim=env.spec.obs_dim,
        action_dim=env.spec.action_dim,
        action_limit=env.spec.action_limit,
        config=cfg.sac,
        device=cfg.device,
    )
    buffer = ReplayBuffer(env.spec.obs_dim, env.spec.action_dim, cfg.sac.replay_size)

    output_dir = cfg.output_dir / cfg.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    obs, _ = env.reset(seed=cfg.carsim_env.seed)
    episode_return = 0.0
    episode_length = 0
    episode_index = 0
    last_update_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []

    try:
        for step in range(1, cfg.total_steps + 1):
            if step <= cfg.sac.warmup_steps:
                action = np.random.uniform(-env.spec.action_limit, env.spec.action_limit, size=(env.spec.action_dim,)).astype(np.float32)
            else:
                action = agent.act(obs, deterministic=False).astype(np.float32)

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            buffer.add(obs, action, reward, next_obs, done)
            obs = next_obs
            episode_return += reward
            episode_length += 1

            if buffer.size >= cfg.sac.train_start:
                for _ in range(cfg.sac.updates_per_step):
                    batch = buffer.sample(cfg.sac.batch_size)
                    last_update_metrics = agent.update(batch)

            if done:
                final_error = info.get("position_error", info.get("preview_error"))
                history.append(
                    {
                        "step": step,
                        "episode": episode_index,
                        "episode_return": episode_return,
                        "episode_length": episode_length,
                        "final_error": None if final_error is None else float(final_error),
                    }
                )
                obs, _ = env.reset()
                episode_return = 0.0
                episode_length = 0
                episode_index += 1

            if step % cfg.log_interval == 0:
                log_payload = {
                    "step": step,
                    "episodes": episode_index,
                    "buffer_size": buffer.size,
                    **last_update_metrics,
                }
                print(json.dumps(log_payload, ensure_ascii=False))

            # CarSim evaluation repeatedly reconstructs the solver/backend and
            # is less stable than the training loop itself, so keep periodic
            # eval disabled during CarSim training runs unless a separate eval
            # pass is launched explicitly.
            should_eval = (not args.skip_eval) and cfg.env_name != "carsim"
            if should_eval and step % cfg.eval_interval == 0:
                metrics = evaluate(agent, cfg, cfg.eval_episodes, cfg.carsim_env.seed + 10_000 + step)
                payload = {"step": step, **metrics}
                print(json.dumps(payload, ensure_ascii=False))
                torch.save(agent.state_dict(), output_dir / f"checkpoint_step_{step}.pt")

        if (not args.skip_eval) and cfg.env_name != "carsim":
            metrics = evaluate(agent, cfg, cfg.eval_episodes, cfg.carsim_env.seed + 99_999)
            print(json.dumps({"final": True, **metrics}, ensure_ascii=False))
        else:
            print(json.dumps({"final": True, "eval_skipped": True, "env": cfg.env_name}, ensure_ascii=False))
        torch.save(agent.state_dict(), output_dir / "final_model.pt")
    finally:
        if hasattr(env, "close"):
            env.close()

    with open(output_dir / "train_history.json", "w", encoding="utf-8") as fp:
        json.dump(history, fp, ensure_ascii=False, indent=2)

    with open(output_dir / "config.json", "w", encoding="utf-8") as fp:
        json.dump(
            {
                "total_steps": cfg.total_steps,
                "seed": cfg.carsim_env.seed,
                "device": cfg.device,
                "carsim_env": cfg.carsim_env.__dict__,
                "sac": cfg.sac.__dict__,
            },
            fp,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()
