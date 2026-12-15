"""Default topic contracts; all duration values are seconds or explicit steps."""

MAX_ODOM_HOLD_TIMEOUT = 1.0


def checked_odom_hold_timeout(value):
    duration = float(value)
    if not 0.0 <= duration <= MAX_ODOM_HOLD_TIMEOUT:
        raise ValueError(f'odom_hold_timeout must be between 0 and {MAX_ODOM_HOLD_TIMEOUT:.2f} s')
    return duration


DEFAULTS = {
    'sample_period': 0.05,
    'sensor_sample_output_topic': '',
    'sensor_feedback_topic': '/vehicle/steering_angle',
    'sensor_feedback_valid_topic': '/vehicle/steering_angle_valid',
    'sensor_feedback_timeout': 0.35,
    'sensor_feedback_max_angle': 0.6108652381980153,
    'state_lower_steps': 0, 'state_upper_steps': 0,
    'control_lower_steps': 0, 'control_upper_steps': 0,
    'state_update_steps': 1, 'control_update_steps': 1,
    'state_seed_scale': 1000, 'control_seed_scale': 2000,
    'delay_throttle': False,
    'odom_hold_timeout': 0.0,
    'input_timeout': 0.25, 'max_timer_gap': 0.25,
    'execution_timeout': 0.25,
    'max_abs_steering_rad': 0.5235987755982988,
    'state_input_topic': '/vehicle/odometry',
    'state_valid_input_topic': '/vehicle/localization_valid',
    'state_output_topic': '/delay/vehicle/odometry',
    'speed_output_topic': '/delay/vehicle/estimated_speed',
    'state_valid_output_topic': '/delay/vehicle/localization_valid',
    'steering_input_topic': '/truck/cmd_steering_angle',
    'throttle_input_topic': '/truck/cmd_throttle',
    'steering_output_topic': '/delay/actuation/steering_angle',
    'throttle_output_topic': '/delay/actuation/throttle',
    'controller_valid_topic': '/tracking/controller_valid',
    'safety_enabled_topic': '/tracking/safety_enabled',
    'emergency_stop_topic': '/truck/emergency_stop',
    'goal_reached_topic': '/tracking/goal_reached',
}
