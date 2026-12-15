"""Expose AGX's real, synchronous ML-Agents player as the rrl_car vehicle backend."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel

from common import VehicleState
from gazebo_sim.domain_randomization import SimToReal
from agx_residual_environment import AgxResidualEnvironment


class AgxEnvironment(AgxResidualEnvironment):
    """The reference tracking loop with its physics backend set to Unity AGX."""

    def __init__(self, config, player, log, *, port=5005, graphical=False, domain_seed=None,
                 mix_nominal=False, eth_v2=False):
        super().__init__(config, allow_direct_steering=True, eth_v2=eth_v2)
        if config.sample_time != 0.05 or config.steer_limit_deg != math.degrees(0.4):
            raise ValueError('The AGX scene uses a 50 ms control interval and ±0.4 rad commands')
        self.backend = AgxBackend(self, player, log, port, graphical, domain_seed, mix_nominal)


class AgxBackend:
    def __init__(self, environment, player, log, port, graphical, domain_seed, mix_nominal):
        self.environment = environment
        self.log = Path(log)
        self.port = port
        self.graphical = graphical
        self.domain_seed = domain_seed
        self.mix_nominal = mix_nominal
        self.player = player
        self.connection = None
        self.parameters = EnvironmentParametersChannel()
        self.engine = EngineConfigurationChannel()
        self.profile = SimToReal.from_config(environment.config.sim_to_real)
        self.behavior = 'TruckTracking?team=0'
        self.t_stop = environment.config.sim_time
        self.t_current = 0.0
        self.steering_telemetry = {}
        self.episode_metadata = {}
        self.last_reset = -1

    def reset(self, *, episode_seed):
        env = self.environment
        seed = episode_seed if self.domain_seed is None else self.domain_seed
        physics_rng, actuator_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
        nominal = self.mix_nominal and env.episode_number % 2 == 1
        physics = None if nominal else self.profile.scales
        actuator = None if nominal else self.profile.actuator
        # AGX uses the imported truck's mass/inertia and tire materials; apply
        # scale factors to those assets. The Gazebo axle-load override is SDF-specific.
        mass = physics_rng.uniform(*physics['mass']) if physics else 1.0
        friction = physics_rng.uniform(*physics['friction']) if physics else 1.0
        sampled = {key: float(actuator_rng.uniform(*bounds)) for key, bounds in (actuator or {}).items()}
        settings = {
            'mass_scale': mass, 'friction_scale': friction,
            'steer_tau': sampled.get('tau_s', 0.0), 'steer_lag': sampled.get('delay_s', 0.0),
            'steer_noise': sampled.get('noise_std_rad', 0.0),
            'noise_seed': int(actuator_rng.integers(0, 2**24)),
            'route': env.current_scene_id, 'lateral_offset': env.initial_offset,
        }
        self.episode_metadata = {'domain_seed': seed, **settings}
        for key, value in settings.items():
            self.parameters.set_float_parameter(key, value)
        if self.connection is None:
            self.engine.set_configuration_parameters(time_scale=1, target_frame_rate=-1)
            self.connection = UnityEnvironment(
                file_name=str(self.player) if self.player else None, base_port=self.port,
                seed=env.seed, no_graphics=not self.graphical, timeout_wait=90,
                additional_args=['-logFile', str(self.log)] if self.player else None,
                side_channels=[self.parameters, self.engine],
            )
        self.connection.reset()
        self.t_current = 0.0
        self.ticks = 0
        self.read_state(reset=True)
        if abs(self.vehicle.x) > 0.015 or abs(self.vehicle.y) > 0.015 or abs(self.vehicle.vx) > 0.04:
            raise RuntimeError(f'AGX did not reset to the stationary rear-axle origin: {self.vehicle}')

    def set_control(self, steering_deg, speed_mps):
        self.control = np.asarray([[math.radians(steering_deg) / 0.4, speed_mps / 1.5]], dtype=np.float32)

    def step_control_interval(self):
        self.connection.set_actions(self.behavior, ActionTuple(continuous=self.control))
        self.connection.step()
        self.ticks += 1
        self.t_current = self.ticks * self.environment.config.sample_time
        self.read_state(reset=False)

    def read_state(self, *, reset):
        decisions, terminals = self.connection.get_steps(self.behavior)
        if len(decisions) != 1 or len(terminals) or len(decisions.obs) != 1:
            raise RuntimeError('The training scene must provide exactly one active truck')
        values = decisions.obs[0][0]
        if values.shape != (10,) or not np.isfinite(values).all():
            raise RuntimeError(f'Invalid AGX truck telemetry: {values!r}')
        x, y, yaw, vx, vy, yaw_rate, steering, target, serial, native_time = map(float, values)
        if (reset and serial <= self.last_reset) or (not reset and serial != self.last_reset):
            raise RuntimeError(f'Unexpected Unity episode serial {serial}, previous {self.last_reset}')
        self.last_reset = serial
        if reset:
            self.native_start = native_time
        elif abs(native_time - self.native_start - self.t_current) > 1e-4:
            raise RuntimeError(f'AGX native clock {native_time} disagrees with 50 ms sampling at {self.t_current}')
        beta = math.atan2(vy, max(abs(vx), 0.1))
        self.vehicle = VehicleState(x, y, yaw, vx, vy, yaw_rate, beta, math.degrees(steering))
        self.steering_telemetry = {'actuator_target_rad': target, 'front_steering_rad': steering,
                                   'steering_feedback_rad': steering}

    def state(self):
        return self.vehicle

    def terminate(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
