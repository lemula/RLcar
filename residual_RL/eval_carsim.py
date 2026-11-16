from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from residual_RL.config import TrainConfig
from residual_RL.sac_agent import SacAgent
from residual_RL.train_sac import make_env, parse_delay_tuple, resolve_device
from tracking_logic import save_trajectory_plot


def infer_backbone_type(state: dict) -> str:
    if "backbone_type" in state:
        return str(state["backbone_type"]).lower()
    actor_state = state.get("actor", {})
    if any(key.startswith("backbone.gru.") for key in actor_state.keys()):
        return "gru"
    if any(key.startswith("backbone.blocks.") for key in actor_state.keys()):
        return "tcm"
    return "gru"


def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Evaluate a trained residual policy on the CarSim residual environment.")
    parser.add_argument("--model", required=True, help="Path to a saved final_model.pt checkpoint.")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=defaults.carsim_env.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--scene-id", type=int, default=1)
    parser.add_argument("--sim-time", type=float, default=defaults.carsim_env.sim_time)
    parser.add_argument("--max-steps", type=int, default=defaults.carsim_env.max_steps)
    parser.add_argument("--target-speed", type=float, default=defaults.carsim_env.target_speed)
    parser.add_argument("--delay", default="2,7,4,8")
    parser.add_argument("--no-pid-base", action="store_true", help="Disable PID base control and use pure RL output only.")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--show-plot", action="store_true")
    return parser.parse_args()


def load_agent(model_path: Path, cfg: TrainConfig, device: str) -> SacAgent:
    state = torch.load(model_path, map_location=device)
    cfg.sac.backbone_type = infer_backbone_type(state)
    env = make_env(cfg)
    try:
        agent = SacAgent(
            obs_dim=env.spec.obs_dim,
            action_dim=env.spec.action_dim,
            action_limit=env.spec.action_limit,
            config=cfg.sac,
            device=device,
        )
    finally:
        if hasattr(env, "close"):
            env.close()
    agent.actor.load_state_dict(state["actor"])
    agent.critic1.load_state_dict(state["critic1"])
    agent.critic2.load_state_dict(state["critic2"])
    agent.target_critic1.load_state_dict(state["target_critic1"])
    agent.target_critic2.load_state_dict(state["target_critic2"])
    agent.log_alpha.data.copy_(state["log_alpha"].to(agent.device))
    return agent


def save_trajectory_csv(csv_path: Path, trajectory_rows: list[dict[str, float]]) -> None:
    if not trajectory_rows:
        return
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(trajectory_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trajectory_rows)


def main() -> None:
    args = parse_args()
    cfg = TrainConfig()
    cfg.env_name = "carsim"
    cfg.device = resolve_device(args.device)
    cfg.carsim_env.seed = args.seed
    cfg.carsim_env.scene_id = args.scene_id
    cfg.carsim_env.sim_time = args.sim_time
    cfg.carsim_env.max_steps = args.max_steps
    cfg.carsim_env.target_speed = args.target_speed
    cfg.carsim_env.use_pid_base = not args.no_pid_base
    cfg.carsim_env.near_zero_delay = parse_delay_tuple(args.delay)
    cfg.carsim_env.scene_id_choices = (args.scene_id,)
    cfg.carsim_env.delay_choices = (cfg.carsim_env.near_zero_delay,)

    model_path = Path(args.model)
    output_dir = Path(args.output_dir) if args.output_dir else model_path.parent / "eval_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    agent = load_agent(model_path, cfg, cfg.device)
    env = make_env(cfg)
    episodes = []
    try:
        for episode in range(args.episodes):
            obs, info = env.reset(seed=args.seed + episode)
            done = False
            total_reward = 0.0
            step_count = 0
            last_info = dict(info)
            trajectory_rows: list[dict[str, float]] = []
            while not done:
                action = agent.act(obs, deterministic=args.deterministic)
                obs, reward, terminated, truncated, last_info = env.step(action.astype(np.float32))
                total_reward += reward
                step_count += 1
                trajectory_rows.append(
                    {
                        "step": step_count,
                        "time_s": float(last_info.get("time_s", 0.0)),
                        "x": float(last_info.get("x", 0.0)),
                        "y": float(last_info.get("y", 0.0)),
                        "yaw_rad": float(last_info.get("yaw_rad", 0.0)),
                        "beta_rad": float(last_info.get("beta_rad", 0.0)),
                        "speed_mps": float(last_info.get("speed_mps", 0.0)),
                        "yaw_rate_radps": float(last_info.get("yaw_rate_radps", 0.0)),
                        "base_control": float(last_info.get("base_control", 0.0)),
                        "residual": float(last_info.get("residual", 0.0)),
                        "fused_control": float(last_info.get("fused_control", 0.0)),
                        "applied_control": float(last_info.get("applied_control", 0.0)),
                        "preview_error": float(last_info.get("preview_error", 0.0)),
                        "yaw_error_deg": float(last_info.get("yaw_error_deg", 0.0)),
                        "path_index": int(last_info.get("path_index", 0)),
                        "state_delay": int(last_info.get("state_delay", 0)),
                        "control_delay": int(last_info.get("control_delay", 0)),
                    }
                )
                done = terminated or truncated

            delay_tag = "".join(str(v) for v in cfg.carsim_env.near_zero_delay)
            stem = f"scene{args.scene_id}_delay{delay_tag}_episode{episode:02d}"
            save_trajectory_csv(output_dir / f"{stem}.csv", trajectory_rows)
            if getattr(env, "path", None) is not None:
                save_trajectory_plot(
                    env.path,
                    trajectory_rows,
                    str(output_dir / f"{stem}.png"),
                    show_plot=args.show_plot and episode == 0,
                )
            episodes.append(
                {
                    "episode": episode,
                    "return": float(total_reward),
                    "length": step_count,
                    "preview_error": float(last_info.get("preview_error", 0.0)),
                    "yaw_error_deg": float(last_info.get("yaw_error_deg", 0.0)),
                    "path_index": int(last_info.get("path_index", 0)),
                }
            )
    finally:
        if hasattr(env, "close"):
            env.close()

    summary = {
        "episodes": episodes,
        "return_mean": float(np.mean([item["return"] for item in episodes])) if episodes else 0.0,
        "length_mean": float(np.mean([item["length"] for item in episodes])) if episodes else 0.0,
        "preview_error_mean": float(np.mean([item["preview_error"] for item in episodes])) if episodes else 0.0,
        "output_dir": str(output_dir),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
