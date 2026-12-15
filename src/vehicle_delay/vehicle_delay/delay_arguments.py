"""py_car-compatible ho1,ho2,hi1,hi2 delay-step arguments."""

import tempfile

import yaml

from .core import DelaySpec
from .settings import checked_odom_hold_timeout


def parse_near_zero_delay(text):
    if not isinstance(text, str) or len(text.split(',')) != 4:
        raise ValueError('near_zero_delay requires ho1,ho2,hi1,hi2: four comma-separated integers')
    try:
        values = tuple(int(part.strip()) for part in text.split(','))
    except ValueError as error:
        raise ValueError('near_zero_delay requires four integers') from error
    DelaySpec(values[0], values[1])
    DelaySpec(values[2], values[3])
    return values


def resolved_delay_file(filename, near_zero_delay='__from_config__',
                        odom_hold_timeout='__from_config__'):
    """Create a resolved snapshot shared by relay, age budgets and recorder."""
    if near_zero_delay == odom_hold_timeout == '__from_config__':
        return filename
    from .launch_support import delay_parameters
    parameters = delay_parameters(filename)
    if near_zero_delay != '__from_config__':
        values = parse_near_zero_delay(near_zero_delay)
        parameters.update(zip(('state_lower_steps', 'state_upper_steps',
                               'control_lower_steps', 'control_upper_steps'), values))
    if odom_hold_timeout != '__from_config__':
        parameters['odom_hold_timeout'] = checked_odom_hold_timeout(odom_hold_timeout)
    # Keep the resolved file for recorded experiment provenance and diagnosis.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                     prefix='rlcar_delay_', suffix='.yaml', delete=False) as stream:
        yaml.safe_dump({'vehicle_delay': {'ros__parameters': parameters}}, stream)
        return stream.name
