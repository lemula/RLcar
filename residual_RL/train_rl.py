from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from residual_RL.config import TrainConfig
from residual_RL.replay_buffer import ReplayBuffer
from residual_RL.sac_agent import SacAgent
from residual_RL.train_sac import (
    evaluate,
    make_env,
    parse_delay_options,
    parse_delay_tuple,
    parse_scene_ids,
    resolve_device,
    set_seed,
)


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
    parser = argparse.ArgumentParser(description="Resume SAC residual-controller training from an existing checkpoint.")
    parser.add_argument("--resume-model", required=True, help="Path to a saved final_model.pt checkpoint.")
    parser.add_argument("--total-steps", type=int, default=defaults.total_steps)
    parser.add_argument("--seed", type=int, default=defaults.carsim_env.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--output-dir", default=str(defaults.output_dir))
    parser.add_argument("--run-name", default=f"{defaults.run_name}_resume")
    parser.add_argument("--env", choices=("carsim",), default=defaults.env_name)
    parser.add_argument("--eval-episodes", type=int, default=defaults.eval_episodes)
    parser.add_argument("--eval-interval", type=int, default=defaults.eval_interval)
    parser.add_argument("--log-interval", type=int, default=defaults.log_interval)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--carsim-scene-id", type=int, default=defaults.carsim_env.scene_id)
    parser.add_argument("--carsim-scene-ids", default=",".join(str(item) for item in defaults.carsim_env.scene_id_choices))
    parser.add_argument("--carsim-sim-time", type=float, default=defaults.carsim_env.sim_time)
    parser.add_argument("--carsim-max-steps", type=int, default=defaults.carsim_env.max_steps)
    parser.add_argument("--carsim-target-speed", type=float, default=defaults.carsim_env.target_speed)
    parser.add_argument("--carsim-delay", default=",".join(str(v) for v in defaults.carsim_env.near_zero_delay))
    parser.add_argument(
        "--carsim-delay-options",
        default=";".join(",".join(str(v) for v in item) for item in defaults.carsim_env.delay_choices),
    )
    return parser.parse_args()


def load_agent_from_checkpoint(
    model_path: Path,
    cfg: TrainConfig,
    device: str,
) -> tuple[SacAgent, int]:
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
    resume_step = int(state.get("resume_step", 0))
    return agent, resume_step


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
    cfg.carsim_env.scene_id = args.carsim_scene_id
    cfg.carsim_env.scene_id_choices = parse_scene_ids(args.carsim_scene_ids)
    cfg.carsim_env.sim_time = args.carsim_sim_time
    cfg.carsim_env.max_steps = args.carsim_max_steps
    cfg.carsim_env.target_speed = args.carsim_target_speed
    cfg.carsim_env.near_zero_delay = parse_delay_tuple(args.carsim_delay)
    cfg.carsim_env.delay_choices = parse_delay_options(args.carsim_delay_options)

    resume_model = Path(args.resume_model)
    if not resume_model.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_model}")

    set_seed(cfg.carsim_env.seed)
    env = make_env(cfg)
    agent, resume_step = load_agent_from_checkpoint(resume_model, cfg, cfg.device)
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
        for local_step in range(1, cfg.total_steps + 1):
            global_step = resume_step + local_step
            if local_step <= cfg.sac.warmup_steps:
                action = torch.empty(env.spec.action_dim, device="cpu").uniform_(
                    -env.spec.action_limit,
                    env.spec.action_limit,
                ).numpy().astype("float32")
            else:
                action = agent.act(obs, deterministic=False).astype("float32")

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
                        "resume_step": resume_step,
                        "step": global_step,
                        "episode": episode_index,
                        "episode_return": episode_return,
                        "episode_length": episode_length,
                        "final_error": None if final_error is None else float(final_error),
                        "scene_id": int(info.get("scene_id", 0)),
                        "delay_tuple": ",".join(str(v) for v in info.get("delay_tuple", cfg.carsim_env.near_zero_delay)),
                    }
                )
                obs, _ = env.reset()
                episode_return = 0.0
                episode_length = 0
                episode_index += 1

            if local_step % cfg.log_interval == 0:
                log_payload = {
                    "resume_step": resume_step,
                    "step": global_step,
                    "episodes": episode_index,
                    "buffer_size": buffer.size,
                    **last_update_metrics,
                }
                print(json.dumps(log_payload, ensure_ascii=False))

            should_eval = (not args.skip_eval) and cfg.env_name != "carsim"
            if should_eval and local_step % cfg.eval_interval == 0:
                metrics = evaluate(agent, cfg, cfg.eval_episodes, cfg.carsim_env.seed + 10_000 + local_step)
                payload = {"resume_step": resume_step, "step": global_step, **metrics}
                print(json.dumps(payload, ensure_ascii=False))
                torch.save(agent.state_dict(), output_dir / f"checkpoint_step_{global_step}.pt")

        if (not args.skip_eval) and cfg.env_name != "carsim":
            metrics = evaluate(agent, cfg, cfg.eval_episodes, cfg.carsim_env.seed + 99_999)
            print(json.dumps({"final": True, "resume_step": resume_step, **metrics}, ensure_ascii=False))
        else:
            print(json.dumps({"final": True, "eval_skipped": True, "env": cfg.env_name, "resume_step": resume_step}, ensure_ascii=False))

        state = agent.state_dict()
        state["resume_step"] = resume_step + cfg.total_steps
        torch.save(state, output_dir / "final_model.pt")
    finally:
        if hasattr(env, "close"):
            env.close()

    with open(output_dir / "train_history.json", "w", encoding="utf-8") as fp:
        json.dump(history, fp, ensure_ascii=False, indent=2)

    with open(output_dir / "config.json", "w", encoding="utf-8") as fp:
        json.dump(
            {
                "resume_model": str(resume_model),
                "resume_step": resume_step,
                "additional_steps": cfg.total_steps,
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
