"""Command-line entry with py_car's --near-zero-delay tuple syntax."""

import argparse
import os

from vehicle_delay.delay_arguments import parse_near_zero_delay


def launch_command(argv=None):
    parser = argparse.ArgumentParser(
        description='Pure Pursuit + sampled delay + optional SAC. Preview by default.',
        allow_abbrev=False)
    parser.add_argument('--near-zero-delay', required=True, metavar='ho1,ho2,hi1,hi2',
                        help='state lower, state upper, control lower, control upper; sample steps')
    args, forwarded = parser.parse_known_args(argv)
    try:
        values = parse_near_zero_delay(args.near_zero_delay)
    except ValueError as error:
        parser.error(str(error))
    for item in forwarded:
        if ':=' not in item or item.startswith('-'):
            parser.error('remaining arguments must use ROS launch name:=value syntax: '+item)
        if item.split(':=', 1)[0] == 'near_zero_delay':
            parser.error('specify the delay only through --near-zero-delay')
    return ['ros2', 'launch', 'sac_residual_tracking', 'pure_pursuit_sac_delay.launch.py',
            'near_zero_delay:='+','.join(map(str, values)), *forwarded]


def main():
    command = launch_command()
    os.execvp(command[0], command)
