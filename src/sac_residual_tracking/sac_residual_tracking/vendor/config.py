from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class CarSimEnvConfig:
    feature_dim: int = 7
    window_len: int = 8
    obs_dim: int = 56
    action_dim: int = 1
    use_pid_base: bool = False
    residual_limit: float = 2.0
    residual_rate_limit: float = 0.1
    scene_id: int = 1
    scene_id_choices: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
    sim_time: float = 200.0
    x_res: float = 0.1
    wheelbase: float = 2.35
    sample_time: float = 0.05
    preview_time: float = 0.30
    target_speed: float = 25.0
    near_zero_delay: Tuple[int, int, int, int] = (0, 0, 0, 0)
    delay_choices: Tuple[Tuple[int, int, int, int], ...] = (
        (0, 0, 0, 0),
        (0, 9, 0, 9),
        (2, 7, 2, 7),
        (0, 9, 2, 7),
        (7, 8, 7, 8),
        (4, 8, 4, 8),
    )
    delay_freq: int = 1
    sensor_dis_mode: int = 2
    control_dis_mode: int = 2
    max_steps: int = 6000
    terminate_preview_error_m: float = 6.0
    terminate_yaw_error_deg: float = 60.0
    reward_yaw_weight: float = 2.0
    reward_preview_weight: float = 3.0
    reward_yaw_rate_weight: float = 0.2
    reward_control_delta_weight: float = 0.05
    reward_residual_weight: float = 0.02
    seed: int = 7


@dataclass
class SacConfig:
    gamma: float = 0.9
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    batch_size: int = 256
    replay_size: int = 200_000
    hidden_dim: int = 128
    backbone_type: str = "tcm"
    warmup_steps: int = 2_000
    train_start: int = 2_000
    updates_per_step: int = 5
    target_entropy: Optional[float] = None


@dataclass
class DdpgConfig:
    gamma: float = 0.9
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    batch_size: int = 256
    replay_size: int = 200_000
    hidden_dim: int = 128
    backbone_type: str = "tcm"
    warmup_steps: int = 2_000
    train_start: int = 2_000
    updates_per_step: int = 5
    exploration_noise: float = 0.1


@dataclass
class TrainConfig:
    carsim_env: CarSimEnvConfig = field(default_factory=CarSimEnvConfig)
    sac: SacConfig = field(default_factory=SacConfig)
    ddpg: DdpgConfig = field(default_factory=DdpgConfig)
    total_steps: int = 10_000
    eval_interval: int = 5_000
    eval_episodes: int = 5
    log_interval: int = 1_000
    device: str = "cuda"
    output_dir: Path = Path("residual_RL") / "outputs"
    run_name: str = "scene_all_delay_mix"
    env_name: str = "carsim"
