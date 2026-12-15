"""In-memory kinematic screening with PP4, command rate limit and artificial delays.
Run after sourcing RLcar/setup_env.sh. No ROS initialization or hardware I/O.
"""
import argparse
import json
import math

from eth_shadow.adapter import ROUTES, Shadow, Template
from eth_shadow.control import Loop, validate_bounds
from eth_shadow.policy import Student, model_dir
from eth_shadow.protocol import DT
from truck_path_tracking.safety_supervisor import SafetySupervisor
from vehicle_delay.core import CommandSession, DelaySpec
from vehicle_delay.delay_arguments import parse_near_zero_delay


def run(student, name, bounds):
    route = Template(name)
    loop = Loop(Shadow(route, student), bounds)
    relay = CommandSession(DelaySpec(*bounds[2:], seed_scale=2000))
    x = y = yaw = speed = sent = wheel = 0.
    errors = []
    reason = 'timeout'
    for tick in range(20 + math.ceil(1.5*route.s[-1]/(.15*DT))):
        now = tick*DT
        sample = (10**9 + tick*50000000, x, y, yaw, speed, 0.,
                  speed*math.tan(wheel)/.51, wheel)
        try:
            decision, _ = loop.update(sample, sent, tick >= 20, now)
        except ValueError as exc:
            reason = str(exc)
            break
        if tick < 20:
            continue
        errors.append(decision['live_ey_m'])
        if decision['reason'] != 'tracking':
            reason = decision['reason']
            break
        sent = SafetySupervisor.rate_limit(sent, decision['raw_steering_rad'], .4*DT)
        wheel = -relay.step(sent, .15, now, True)[0] if bounds[-1] else -sent
        speed = .15
        angle = speed*DT*math.tan(wheel)/.51
        x += speed*DT*math.cos(yaw+angle/2)
        y += speed*DT*math.sin(yaw+angle/2)
        yaw += angle
    return dict(path=name, bounds=bounds, stop=reason, steps=len(errors), station_m=route.station,
                rmse_m=math.sqrt(sum(z*z for z in errors)/len(errors)) if errors else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delay', nargs='+', default=['0,0,0,0', '8,9,8,9'])
    parser.add_argument('--paths', choices=ROUTES, nargs='+', default=ROUTES)
    args = parser.parse_args()
    model = Student(model_dir())
    for config in args.delay:
        spec = validate_bounds(parse_near_zero_delay(config))
        for filename in args.paths:
            print(json.dumps(run(model, filename, spec), allow_nan=False), flush=True)
