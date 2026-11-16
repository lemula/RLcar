from __future__ import annotations

import math
import os
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np

from carsim_backend import CarSimBackend
from delay import create_delay_system
from pid_controller import build_pid_controller, compute_pid_command, compute_speed_command
from residual_RL.config import CarSimEnvConfig
from residual_RL.envs.base_env import EnvSpec, ResidualEnv
from tracking_logic import compute_tracking_error
from trajectory_generation import generate_trajectory


CURRENT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))


class CarSimResidualEnv(ResidualEnv):
    """
    Minimal CarSim-backed residual control environment.

    The base controller is the existing PID controller. The SAC policy outputs
    a bounded steering residual which is fused with the PID steering command
    before passing through the fixed delay channels.
    """

    def __init__(self, config: CarSimEnvConfig):
        self.config = config
        self.spec = EnvSpec(obs_dim=config.obs_dim, action_dim=config.action_dim, action_limit=config.residual_limit)
        self.rng = np.random.default_rng(config.seed)
        self.backend = None
        self.delay_system = None
        self.controller = None
        self.path = None
        self.obs_buffer = deque(maxlen=config.window_len)
        self.clock = 0
        self.time_now = 0.0
        self.obs_buffer.clear()
        self.last_delayed_error = None
        self.last_actual_error = None
        self.last_base_control = 0.0
        self.last_residual = 0.0
        self.last_fused_control = 0.0
        self.last_applied_control = 0.0
        self.last_speed_command = 0.0
        self.last_state_delay = 0
        self.last_control_delay = 0
        self.last_index = 0
        self.last_actual_index = 0
        self.current_scene_id = config.scene_id
        self.current_delay_tuple = config.near_zero_delay
        self.current_obs = None

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.close()
        self.clock = 0
        self.time_now = 0.0
        self.last_delayed_error = None
        self.last_actual_error = None
        self.last_base_control = 0.0
        self.last_residual = 0.0
        self.last_fused_control = 0.0
        self.last_applied_control = 0.0
        self.last_speed_command = self.config.target_speed
        self.last_index = 0
        self.last_actual_index = 0
        self.current_scene_id = self._sample_scene_id()
        self.current_delay_tuple = self._sample_delay_tuple()

        path_kwargs = {
            "scene_id": self.current_scene_id,
            "x_res": self.config.x_res,
            "speed": self.config.target_speed,
            "wheelbase": self.config.wheelbase,
        }
        if self.current_scene_id == 4:
            path_kwargs["radius"] = 180.0
        self.path = generate_trajectory(**path_kwargs)
        self.controller = build_pid_controller(
            speed=self.config.target_speed,
            sample_time=self.config.sample_time,
            preview_time=self.config.preview_time,
            wheelbase=self.config.wheelbase,
        )
        self.backend = CarSimBackend(
            os.path.join(CURRENT_DIR, "simfile.sim"),
            self.controller.sample_time,
            self.controller.target_speed,
            requested_t_stop=self.config.sim_time,
        )

        ho1, ho2, hi1, hi2 = self.current_delay_tuple
        initial_state = self.backend.state()
        self.delay_system = create_delay_system(
            sensor_delay_lb=ho1,
            sensor_delay_ub=ho2,
            control_delay_lb=hi1,
            control_delay_ub=hi2,
            delay_freq=self.config.delay_freq,
            initial_state=initial_state,
            initial_control=0.0,
            sensor_dis_mode=self.config.sensor_dis_mode,
            control_dis_mode=self.config.control_dis_mode,
        )

        delayed_state, self.last_state_delay = self.delay_system.state_channel.step(clock=0, value=initial_state)
        delayed_error = compute_tracking_error(delayed_state, self.path, self.controller.preview_distance, self.last_index)
        self.last_index = delayed_error.path_index
        self.last_delayed_error = delayed_error
        self.last_actual_error = compute_tracking_error(initial_state, self.path, self.controller.preview_distance, self.last_actual_index)
        self.last_actual_index = self.last_actual_error.path_index
        self.current_obs = self._build_observation(
            error=delayed_error,
            yaw_error_delta=0.0,
            preview_error_delta=0.0,
            control_delta=0.0,
            speed=initial_state.vx,
            state_delay=self.last_state_delay,
            control_delay=0,
        )
        feature = self.current_obs.copy()
        for _ in range(self.config.window_len):
            self.obs_buffer.append(feature.copy())
        return self._stack_observation(), {
            "scene_id": self.current_scene_id,
            "delay_tuple": self.current_delay_tuple,
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.backend is not None
        assert self.delay_system is not None
        assert self.controller is not None
        assert self.path is not None
        assert self.last_delayed_error is not None

        delayed_error = self.last_delayed_error
        base_control = 0.0
        if self.config.use_pid_base:
            base_control = compute_pid_command(
                math.degrees(delayed_error.heading_error),
                delayed_error.preview_error,
                delayed_error.ref_curvature,
                self.controller,
            )
        speed_cmd = compute_speed_command(actual_speed=self.backend.state().vx, controller=self.controller)

        residual_cmd = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        residual_cmd = float(np.clip(residual_cmd, -self.config.residual_limit, self.config.residual_limit))
        residual = float(
            np.clip(
                residual_cmd,
                self.last_residual - self.config.residual_rate_limit,
                self.last_residual + self.config.residual_rate_limit,
            )
        )
        fused_control = float(np.clip(base_control + residual, -self.controller.steer_limit_deg, self.controller.steer_limit_deg))
        applied_control, control_delay = self.delay_system.control_channel.step(clock=self.clock, value=fused_control)

        self.backend.set_control(applied_control, speed_cmd)
        self.backend.step_control_interval()
        self.time_now += self.controller.sample_time
        self.clock += 1

        actual_state = self.backend.state()
        actual_error = compute_tracking_error(actual_state, self.path, self.controller.preview_distance, self.last_actual_index)
        self.last_actual_index = actual_error.path_index

        delayed_state, state_delay = self.delay_system.state_channel.step(clock=self.clock, value=actual_state)
        next_delayed_error = compute_tracking_error(delayed_state, self.path, self.controller.preview_distance, self.last_index)
        self.last_index = next_delayed_error.path_index

        yaw_error_delta = next_delayed_error.heading_error - delayed_error.heading_error
        preview_error_delta = next_delayed_error.preview_error - delayed_error.preview_error
        control_delta = applied_control - self.last_applied_control

        reward = self._compute_reward(actual_error, residual, control_delta)
        terminated = self._is_terminated(actual_error)
        truncated = (
            self.time_now >= self.config.sim_time
            or self.clock >= self.config.max_steps
            or actual_error.path_index >= self.path["x"].size - 5
            or self.backend.t_current + 0.5 * self.backend.plant_dt >= self.backend.t_stop
        )

        self.last_delayed_error = next_delayed_error
        self.last_actual_error = actual_error
        self.last_base_control = base_control
        self.last_residual = residual
        self.last_fused_control = fused_control
        self.last_applied_control = applied_control
        self.last_speed_command = speed_cmd
        self.last_state_delay = state_delay
        self.last_control_delay = control_delay
        self.current_obs = self._build_observation(
            error=next_delayed_error,
            yaw_error_delta=yaw_error_delta,
            preview_error_delta=preview_error_delta,
            control_delta=control_delta,
            speed=actual_state.vx,
            state_delay=state_delay,
            control_delay=control_delay,
        )
        self.obs_buffer.append(self.current_obs.copy())
        info = {
            "scene_id": self.current_scene_id,
            "delay_tuple": self.current_delay_tuple,
            "time_s": self.time_now,
            "x": actual_state.x,
            "y": actual_state.y,
            "yaw_rad": actual_state.yaw,
            "beta_rad": actual_state.beta,
            "speed_mps": actual_state.vx,
            "yaw_rate_radps": actual_error.yaw_rate,
            "base_control": base_control,
            "residual": residual,
            "fused_control": fused_control,
            "applied_control": applied_control,
            "speed_command": speed_cmd,
            "preview_error": actual_error.preview_error,
            "yaw_error_deg": math.degrees(actual_error.heading_error),
            "path_index": actual_error.path_index,
            "state_delay": state_delay,
            "control_delay": control_delay,
        }
        return self._stack_observation(), float(reward), terminated, truncated, info

    def close(self) -> None:
        if self.backend is not None:
            self.backend.terminate()
            self.backend = None

    def _build_observation(
        self,
        error,
        yaw_error_delta: float,
        preview_error_delta: float,
        control_delta: float,
        speed: float,
        state_delay: int,
        control_delay: int,
    ) -> np.ndarray:
        return np.array(
            [
                # delay_state_yaw_error
                float(error.heading_error),
                # delay_state_yaw_error_diff
                float(yaw_error_delta),
                # delay_state_preview_error
                float(error.preview_error),
                # delay_state_preview_error_diff
                float(preview_error_delta),
                # control
                float(self.last_applied_control),
                # control_diff
                float(control_delta),
                # curv
                float(error.ref_curvature),
            ],
            dtype=np.float32,
        )

    def _stack_observation(self) -> np.ndarray:
        stacked = np.concatenate(list(self.obs_buffer), axis=0)
        expected_dim = self.config.feature_dim * self.config.window_len
        if stacked.shape[0] != expected_dim:
            raise ValueError(f"Expected stacked obs dim {expected_dim}, got {stacked.shape[0]}")
        return stacked.astype(np.float32, copy=False)

    def _compute_reward(self, actual_error, residual: float, control_delta: float) -> float:
        return (
            -self.config.reward_yaw_weight * actual_error.heading_error * actual_error.heading_error
            -self.config.reward_preview_weight * actual_error.preview_error * actual_error.preview_error
            -self.config.reward_yaw_rate_weight * actual_error.yaw_rate * actual_error.yaw_rate
            -self.config.reward_control_delta_weight * control_delta * control_delta
            -self.config.reward_residual_weight * residual * residual
        )

    def _is_terminated(self, actual_error) -> bool:
        return (
            abs(actual_error.preview_error) > self.config.terminate_preview_error_m
            or abs(math.degrees(actual_error.heading_error)) > self.config.terminate_yaw_error_deg
        )

    def _sample_scene_id(self) -> int:
        choices = tuple(int(item) for item in self.config.scene_id_choices) or (int(self.config.scene_id),)
        return int(self.rng.choice(np.asarray(choices, dtype=np.int64)))

    def _sample_delay_tuple(self) -> Tuple[int, int, int, int]:
        choices = tuple(tuple(int(v) for v in item) for item in self.config.delay_choices) or (
            tuple(int(v) for v in self.config.near_zero_delay),
        )
        return choices[int(self.rng.integers(0, len(choices)))]
