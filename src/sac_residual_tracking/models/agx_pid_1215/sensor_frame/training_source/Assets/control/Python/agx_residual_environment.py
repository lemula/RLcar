"""AGX PID and residual steering control loop, adapted from rrl_car."""
from __future__ import annotations

import math
import copy
import itertools
import numpy as np

from delay import create_delay_system
from pid_controller import build_pid_controller, compute_pid_command, compute_speed_command
from residual_RL.config import GazeboEnvConfig, SacConfig, TrainConfig
from residual_RL.envs.base_env import EnvSpec, ResidualEnv
from residual_RL.observations import (
    DIRECT_STEERING_PROTOCOL, ObservationHistory, PATH_ENDPOINT_RANGE_M, PATH_HISTORY_PROTOCOL,
    PATH_PREVIEW_OFFSETS_M, TARGET_PROTOCOLS, policy_limit, steering_residual,
)
from residual_RL.rewards import reward_breakdown
from residual_RL.training_config import validate_config
from tracking_logic import compute_tracking_error, has_completed_path
from trajectory_generation import generate_trajectory, with_initial_lateral_offset


def nominal_recovery_conditions(cfg):
    """Train-only cycle: every nominal condition, then both recovery signs.

    Recovery examples use the largest configured total delay bound. No
    condition identifiers or delay bounds are exposed to the policy.
    """
    scenes = cfg.scene_id_choices or (cfg.scene_id,)
    gains = cfg.pid_gain_choices or ((cfg.preview_kp, cfg.yaw_kp, cfg.kff_curvature),)
    delays = cfg.delay_choices or (cfg.near_zero_delay,)
    conditions = [(*condition, 0.0) for condition in itertools.product(scenes, gains, delays)]
    hardest = max(delays, key=lambda d: (sum(d), d[1]+d[3]))
    conditions += [(scene, gain, hardest, offset)
                   for scene, gain, offset in itertools.product(scenes, gains, cfg.initial_lateral_offsets_m)
                   if offset != 0.0]
    return conditions


class AgxResidualEnvironment(ResidualEnv):
    def __init__(self, config: GazeboEnvConfig, *, allow_direct_steering=False, eth_v2=False):
        validate_config(TrainConfig(gazebo_env=config, sac=SacConfig(feature_dim=config.feature_dim)),
                        inspect_paths=False, allow_direct_steering=allow_direct_steering)
        self.config = config
        self.direct_steering = config.policy_protocol == DIRECT_STEERING_PROTOCOL
        limit = (math.radians(config.steer_limit_deg) if self.direct_steering else
                 policy_limit(config.policy_protocol, config.residual_limit, config.residual_rate_limit))
        self.spec = EnvSpec(config.obs_dim, config.action_dim, limit)
        self.seed = config.seed
        self.rng = np.random.default_rng(config.seed)
        self.backend = None
        self.history = ObservationHistory(config.window_len, config.policy_protocol)
        self.eth_v2 = eth_v2
        self.eth_tracking = None
        if eth_v2:
            from eth.protocol import OBS, WINDOW
            self.spec.obs_dim = OBS * WINDOW
        self._done = True
        self.episode_number = 0

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
            self.episode_number = 0
        cfg = self.config
        scenes = cfg.scene_id_choices or (cfg.scene_id,)
        schedule = None
        if cfg.balanced_conditions:
            if cfg.balanced_nominal_recovery:
                combinations = nominal_recovery_conditions(cfg)
            else:
                combinations = list(itertools.product(scenes, cfg.pid_gain_choices or
                    ((cfg.preview_kp, cfg.yaw_kp, cfg.kff_curvature),),
                    cfg.delay_choices or (cfg.near_zero_delay,)))
            position = self.episode_number % len(combinations)
            if position == 0:
                self.schedule_order = self.rng.permutation(len(combinations))
            condition_index = int(self.schedule_order[position])
            schedule = combinations[condition_index]
            if cfg.balanced_nominal_recovery:
                offset_choice = schedule[3]
            else:
                cycle = self.episode_number // len(combinations)
                offset_index = condition_index + cycle if cfg.balanced_offset_interleave else cycle
                offset_choice = cfg.initial_lateral_offsets_m[offset_index % len(cfg.initial_lateral_offsets_m)]
        self.current_scene_id = int(schedule[0] if schedule else self.rng.choice(scenes))
        choices = cfg.delay_choices or (cfg.near_zero_delay,)
        self.current_delay_tuple = tuple(schedule[2] if schedule else choices[int(self.rng.integers(len(choices)))])
        if self.eth_v2:
            from eth.protocol import MAX_DELAY
            if max(self.current_delay_tuple) > MAX_DELAY:
                raise ValueError(f'ETH v2 supports delays of at most {MAX_DELAY} steps per link')
        paths = cfg.path_file_choices or (cfg.path_file,)
        self.current_path_file = str(paths[int(self.rng.integers(len(paths)))]) if self.current_scene_id == 2 else ''
        kwargs = {'scene_id': self.current_scene_id, 'speed': cfg.target_speed,
                  'wheelbase': cfg.wheelbase, 'delta_max': math.radians(cfg.steer_limit_deg)}
        if self.current_scene_id == 2:
            kwargs['path_file'] = self.current_path_file
        elif self.current_scene_id == 1:
            kwargs['length'] = cfg.scene1_length
        offsets = cfg.initial_lateral_offsets_m
        self.initial_offset = float(offset_choice if schedule else offsets[0] if len(offsets) == 1 else self.rng.choice(offsets))
        self.path = with_initial_lateral_offset(generate_trajectory(**kwargs), self.initial_offset)
        gains = cfg.pid_gain_choices
        self.pid_gains = (tuple(schedule[1]) if schedule else tuple(gains[int(self.rng.integers(len(gains)))])
                          if gains else (cfg.preview_kp, cfg.yaw_kp, cfg.kff_curvature))
        episode_seed = int(np.random.SeedSequence([self.seed, self.episode_number]).generate_state(1)[0])
        self.episode_number += 1
        self.controller = build_pid_controller(
            speed=cfg.target_speed, sample_time=cfg.sample_time, preview_time=cfg.preview_time,
            preview_distance=cfg.preview_distance, wheelbase=cfg.wheelbase, steer_limit_deg=cfg.steer_limit_deg,
            kp_speed=cfg.kp_speed, ki_speed=cfg.ki_speed, kd_speed=cfg.kd_speed,
            speed_command_min=cfg.speed_command_min, speed_command_max=cfg.speed_command_max,
            speed_integral_limit=cfg.speed_integral_limit,
            kp_yaw=self.pid_gains[1], ki_yaw=0.0, kd_yaw=0.0,
            kp_preview=self.pid_gains[0], ki_preview=0.0, kd_preview=0.0, kff_curvature=self.pid_gains[2],
        )
        self.backend.reset(episode_seed=episode_seed)
        self.clock = 0
        self.last_index = self.last_actual_index = self.body_index = 0
        self.last_applied_control = self.last_residual = 0.0
        # Differences must start from the actual reset state, not delayed data
        # or the last state of the previous episode.
        self.previous_reward_error = None
        self.history.reset()
        initial = self.backend.state()
        if cfg.reward_mode == 'tracking_smoothness':
            self.previous_reward_error = compute_tracking_error(initial, self.path, 0.0, self.body_index)
            self.body_index = self.previous_reward_error.path_index
        ho1, ho2, hi1, hi2 = self.current_delay_tuple
        self.delay_system = create_delay_system(ho1, ho2, hi1, hi2, cfg.delay_freq, initial, 0.0,
                                                cfg.sensor_dis_mode, cfg.control_dis_mode)
        if self.eth_v2:
            from eth.agx_tracking import EthV2Tracking
            self.eth_tracking = EthV2Tracking(self.path, initial, cfg.target_speed)
            # The legacy generators have matching seeds. Use independent,
            # reproducible streams for ETH's two transport links.
            sensor_seed, actuator_seed = np.random.SeedSequence([episode_seed, 0xE7]).generate_state(
                2, dtype=np.uint64)
            self.delay_system.state_channel.generator.seed_scale = int(sensor_seed) + 1
            self.delay_system.control_channel.generator.seed_scale = int(actuator_seed) + 1
        delayed, self.state_delay = self.delay_system.state_channel.step(0, initial)
        self.error = compute_tracking_error(delayed, self.path, cfg.preview_distance, 0)
        self.last_index = self.error.path_index
        self._done = False
        return self.policy_observation(delayed, 0.0), {
            'scene_id': self.current_scene_id, 'path_file': self.current_path_file,
            'delay_tuple': self.current_delay_tuple,
            'initial_lateral_offset_m': self.initial_offset,
            **({} if self.direct_steering else {'pid_gains': self.pid_gains}),
            'domain': self.backend.episode_metadata,
        }

    def step(self, action):
        if self._done or self.backend is None:
            raise RuntimeError('reset() is required before stepping or after an episode ends')
        values = np.asarray(action, dtype=np.float32).reshape(-1)
        if values.size != 1 or not np.isfinite(values).all():
            raise ValueError('action must contain one finite steering command')
        cfg = self.config
        teacher_action = self.teacher_action() if cfg.guided_training else 0.
        current = self.backend.state()
        if self.direct_steering:
            raw = float(np.clip(float(values[0]), -self.spec.action_limit, self.spec.action_limit))
            residual = 0.
            sent = math.degrees(raw)
            steering_info = {'teacher_action': teacher_action, 'target_steering_rad': raw,
                             'sent_steering_rad': math.radians(sent)}
        else:
            base = self.steering_command()
            raw = float(np.clip(values[0], -self.spec.action_limit, self.spec.action_limit))
            residual = steering_residual(cfg.policy_protocol, raw, self.last_residual,
                                         cfg.residual_limit, cfg.residual_rate_limit)
            sent = float(np.clip(base+residual, -self.controller.steer_limit_deg, self.controller.steer_limit_deg))
            steering_info = {
                'pid_preview_kp': self.pid_gains[0], 'pid_yaw_kp': self.pid_gains[1],
                'pid_kff': self.pid_gains[2],
                'teacher_action': teacher_action, 'base_control': base, 'residual_raw': raw,
                'residual': residual, 'fused_control': sent,
            }
        applied, control_delay = self.delay_system.control_channel.step(self.clock, sent)
        speed_command = compute_speed_command(current.vx, self.controller)
        self.backend.set_control(applied, speed_command)
        self.backend.step_control_interval()
        self.clock += 1
        actual = self.backend.state()
        actual_error = compute_tracking_error(actual, self.path, cfg.preview_distance, self.last_actual_index)
        self.last_actual_index = actual_error.path_index
        body = compute_tracking_error(actual, self.path, 0.0, self.body_index)
        self.body_index = body.path_index
        endpoint_distance = math.hypot(actual.x-float(self.path['x'][-1]), actual.y-float(self.path['y'][-1]))
        if self.eth_tracking is not None:
            completed, failed, costs, reward_signals = self.eth_tracking.advance(actual, sent)
            cross_track = self.eth_tracking.error[0]
            station = self.eth_tracking.projection.station
        else:
            completed, failed, costs, reward_signals = self.legacy_reward(
                actual, actual_error, body, endpoint_distance, applied, residual)
            cross_track = body.preview_error
            station = float(self.path['s'][self.body_index])
        terminated = failed or completed

        truncated = not terminated and (
            self.clock >= cfg.max_steps or self.backend.t_current+1e-9 >= cfg.sim_time
            or self.backend.t_current+cfg.sample_time > self.backend.t_stop+1e-9)
        reward = float(sum(costs.values()))
        delayed, self.state_delay = self.delay_system.state_channel.step(self.clock, actual)
        self.error = compute_tracking_error(delayed, self.path, cfg.preview_distance, self.last_index)
        self.last_index = self.error.path_index
        self.last_residual = residual
        self.last_applied_control = applied
        obs = self.policy_observation(delayed, applied, sent=sent, residual=residual,
                                      clock=self.clock, sensor_delay=self.state_delay)
        reason = ('tracking_failure' if failed else 'path_complete' if completed
                  else 'time_limit' if truncated else 'running')
        self._done = terminated or truncated
        info = {
            'scene_id': self.current_scene_id, 'path_file': self.current_path_file,
            'initial_lateral_offset_m': self.initial_offset,
            'delay_tuple': self.current_delay_tuple, 'time_s': self.backend.t_current,
            'x': actual.x, 'y': actual.y, 'yaw_rad': actual.yaw, 'speed_mps': actual.vx,
            **steering_info, 'applied_control': applied, 'speed_command': speed_command,
            'state_delay': self.state_delay, 'control_delay': control_delay,
            'preview_error': actual_error.preview_error, 'yaw_error_deg': math.degrees(actual_error.heading_error),
            'rear_cross_track_error_m': cross_track, 'endpoint_distance_m': endpoint_distance,
            'path_progress_m': station,
            'termination_reason': reason, **self.backend.steering_telemetry, **costs, **reward_signals,
        }
        return obs, reward, bool(terminated), bool(truncated), info

    def legacy_reward(self, actual, actual_error, body, endpoint_distance, applied, residual):
        cfg = self.config
        costs, signals = reward_breakdown(
            cfg, actual_error, body, self.previous_reward_error,
            applied, self.last_applied_control, residual,
        )
        self.previous_reward_error = body
        failed = (abs(actual_error.preview_error) > cfg.terminate_preview_error_m
                  or abs(math.degrees(actual_error.heading_error)) > cfg.terminate_yaw_error_deg)
        completed = not failed and has_completed_path(self.path, self.body_index, endpoint_distance, cfg.endpoint_tolerance)
        end_yaw = float(self.path['yaw'][-1])
        passed = (cfg.stop_after_endpoint and not self.path.get('closed', False)
                  and (actual.x-float(self.path['x'][-1]))*math.cos(end_yaw)
                  + (actual.y-float(self.path['y'][-1]))*math.sin(end_yaw) > .1)
        failed = failed or (passed and not completed)
        if cfg.success_bonus or cfg.failure_penalty:
            costs['reward_terminal'] = cfg.success_bonus if completed else -cfg.failure_penalty if failed else 0.
        return completed, failed, costs, signals

    def policy_observation(self, delayed, applied, **actuation):
        context = self.observation_context()
        if self.eth_tracking is not None:
            return self.eth_tracking.observation(self.state_delay)
        return self.history.step(self.error, applied, speed=delayed.vx, dt=self.config.sample_time,
                                 **actuation, **context)

    def teacher_action(self):
        if self.direct_steering:
            raise RuntimeError('Direct steering training requires an absolute-angle teacher')
        from residual_RL.predictive_teacher import target
        return target(self)

    def steering_command(self):
        error = self.error
        return compute_pid_command(math.degrees(error.heading_error), error.preview_error,
                                   error.ref_curvature, self.controller)

    def observation_context(self):
        if not self.direct_steering and self.config.policy_protocol not in TARGET_PROTOCOLS:
            return {}
        error = self.error
        context = {}
        if not self.direct_steering:
            context['base'] = compute_pid_command(math.degrees(error.heading_error), error.preview_error,
                                                  error.ref_curvature, copy.deepcopy(self.controller))
        if self.config.policy_protocol == 'delay_target':
            context['gains'] = self.pid_gains
        if self.config.policy_protocol in (PATH_HISTORY_PROTOCOL, DIRECT_STEERING_PROTOCOL):
            arc = self.path['s']
            # The cursor is projected from the latest delivered measurement.
            # Preview samples reference geometry without extrapolating the vehicle.
            along = arc[error.path_index]
            curvature = np.interp(along + np.asarray(PATH_PREVIEW_OFFSETS_M), arc, self.path['curvature'])
            context['path_preview'] = (*curvature, min(PATH_ENDPOINT_RANGE_M, arc[-1] - along))
        return context

    def close(self):
        self._done = True
        if self.backend is not None:
            backend, self.backend = self.backend, None
            backend.terminate()
