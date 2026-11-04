"""Read one delay profile and check its wiring against the live PID profiles."""

import math

import yaml

from .core import DelaySpec
from .settings import DEFAULTS


def read_yaml(path):
    with open(path,encoding='utf-8') as stream:
        return yaml.safe_load(stream) or {}


def delay_parameters(path):
    data=read_yaml(path)
    if 'vehicle_delay' not in data:
        raise ValueError('delay YAML must contain vehicle_delay.ros__parameters')
    supplied=data['vehicle_delay'].get('ros__parameters',{})
    unknown=set(supplied)-set(DEFAULTS)-{'use_sim_time'}
    if unknown or supplied.get('use_sim_time',False):
        raise ValueError(f'unknown parameters or unsupported simulated clock: {unknown}')
    p={**DEFAULTS,**{k:v for k,v in supplied.items() if k in DEFAULTS}}
    for prefix in ['state','control']:
        DelaySpec(p[f'{prefix}_lower_steps'],p[f'{prefix}_upper_steps'],
                  p[f'{prefix}_update_steps'],p[f'{prefix}_seed_scale'])
    for name in ['sample_period','input_timeout','execution_timeout']:
        if not math.isfinite(p[name]) or p[name] <= 0:
            raise ValueError(f'invalid {name}')
    return p


def pid_overrides(delay,pid_path,state_path,actuation_path):
    pid_document=read_yaml(pid_path)
    pid=pid_document.get('pid_tracking_controller',{}).get('ros__parameters',{})
    source=read_yaml(state_path).get('mocap_pose_adapter',{}).get('ros__parameters',{})
    actuation=read_yaml(actuation_path)

    def profile(name):
        return {**actuation.get(name,{}).get('ros__parameters',{}),
                **pid_document.get(name,{}).get('ros__parameters',{})}

    safety=profile('tracking_safety_supervisor')
    throttle=profile('fixed_throttle_controller')
    local = bool(pid.get('use_local_coordinates', False))
    if local and not source.get('local_frame_enabled', False):
        raise ValueError('local PID requires local_frame_enabled in the receiver')
    if local and (pid.get('local_frame_id','tracking_local') != source.get('local_frame_id','tracking_local')
                  or pid.get('local_origin_topic','/vehicle/local_origin') != source.get('local_origin_topic','/vehicle/local_origin')):
        raise ValueError('local PID and receiver frame/origin wiring differ')
    input_topic = (source.get('local_odom_topic','/vehicle/local_odometry') if local else
                   source.get('output_odom_topic','/vehicle/odometry'))
    valid_topic = (source.get('local_valid_topic','/vehicle/localization_valid_local') if local else
                   source.get('state_valid_topic','/vehicle/localization_valid'))
    wire={
        'state_input_topic':input_topic,
        'state_valid_input_topic':valid_topic,
        'steering_input_topic':safety.get('output_steering_topic','/truck/cmd_steering_angle'),
        'throttle_input_topic':throttle.get('throttle_topic','/truck/cmd_throttle'),
        'controller_valid_topic':pid.get('controller_valid_topic','/tracking/controller_valid'),
        'safety_enabled_topic':pid.get('safety_enabled_topic','/tracking/safety_enabled'),
        'emergency_stop_topic':safety.get('emergency_stop_topic','/truck/emergency_stop'),
        'goal_reached_topic':'/tracking/goal_reached',
    }
    for key,expected in wire.items():
        if delay[key] != expected:
            raise ValueError(f'{key} does not match source/control wiring: {expected}')
    if (safety.get('odom_topic','/vehicle/odometry') != source.get('output_odom_topic','/vehicle/odometry')
            or safety.get('localization_valid_topic','/vehicle/localization_valid')
            != source.get('state_valid_topic','/vehicle/localization_valid')):
        raise ValueError('safety supervisor must keep the raw, undelayed state inputs')
    rate=float(pid.get('control_rate',20.0))
    if not math.isfinite(rate) or rate <= 0 or abs(1/rate-delay['sample_period']) > 1e-9:
        raise ValueError('delay sample_period must match PID control_rate')
    current_age=float(pid.get('max_pose_age',0.0)) or float(pid.get('pose_timeout',0.25))
    age_budget=max(current_age,delay['input_timeout'] + delay['state_upper_steps']*delay['sample_period'])
    return {
        'odom_topic':delay['state_output_topic'],
        'localization_valid_topic':delay['state_valid_output_topic'],
        'max_pose_age':str(age_budget),
        'allow_state_hold':'true',
        'serial_steering_topic':delay['steering_output_topic'],
        'serial_throttle_topic':delay['throttle_output_topic'],
        'serial_command_timeout':str(delay['execution_timeout']),
    }
