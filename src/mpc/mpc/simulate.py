"""Offline realistic plant simulation CLI for the LTV-MPC package.

Simulates the real vehicle's observed steering servo lag (~0.22 s), safety_supervisor
steering slew limit (0.4 rad/s), and optional sensor + actuation delays without ROS/hardware.
"""
import argparse
import math

import numpy as np
from vehicle_delay.core import CommandSession, DelaySpec

from .control import MpcControlLoop
from .controller import LtvMpcController, MpcConfig
from .route import KNOWN_ROUTES, Route, wrap


def run_simulation(
    path_file: str,
    *,
    delay=(0, 0, 0, 0),
    plant_speed: float = 0.47,
    plant_wheelbase: float = 0.49,
    plant_servo_tau_s: float = 0.22,
    supervisor_rate_radps: float = 0.40,
    delay_compensation_mode: str = 'none',
    config: MpcConfig = None,
) -> dict:
    route = Route(path_file)
    cfg = config or MpcConfig()
    ctrl = LtvMpcController(cfg)
    loop = MpcControlLoop(
        route,
        ctrl,
        bounds=delay,
        delay_compensation_mode=delay_compensation_mode,
    )
    dt = cfg.control_dt
    cmd_relay = (
        CommandSession(DelaySpec(*delay[2:], update_steps=1, seed_scale=2000))
        if delay[3] > 0
        else None
    )

    x = y = yaw = 0.0
    wheel_rad = 0.0
    sup_cmd_rad = 0.0  # Post-safety ROS command (steering_sign = -1)
    max_sup_step = supervisor_rate_radps * dt
    max_steer_rad = cfg.max_steering_rad
    alpha_plant = 1.0 if plant_servo_tau_s <= 1e-6 else (1.0 - math.exp(-dt / plant_servo_tau_s))

    ey_list = []
    solve_ms = []
    reason = 'timeout'
    max_steps = int(route.s[-1] / max(plant_speed, 0.1) / dt * 2.2) + 120

    for k in range(max_steps):
        vx = 0.0 if not loop.active else plant_speed
        yaw_rate = vx * math.tan(wheel_rad) / plant_wheelbase
        stamp = 10**9 + (k + 1) * int(dt * 1e9)
        sample = (stamp, x, y, yaw, vx, 0.0, yaw_rate, wheel_rad)
        try:
            status, _ = loop.update(sample, sup_cmd_rad, enabled=loop.ready, now=k * dt)
        except ValueError as exc:
            reason = str(exc)
            break
        reason = status['reason']
        if reason == 'goal_reached':
            break
        if reason == 'tracking':
            ey_list.append(status['live_ey_m'])
            solve_ms.append(status['solve_time_ms'])
            raw_rad = float(np.clip(status['raw_steering_rad'], -max_steer_rad, max_steer_rad))
            sup_cmd_rad = float(
                np.clip(
                    sup_cmd_rad + np.clip(raw_rad - sup_cmd_rad, -max_sup_step, max_sup_step),
                    -max_steer_rad,
                    max_steer_rad,
                )
            )
            if cmd_relay is not None:
                exec_rad, _ = cmd_relay.step(sup_cmd_rad, 0.15, k * dt, True)
            else:
                exec_rad = sup_cmd_rad
            target_wheel = -exec_rad
            wheel_rad += alpha_plant * (target_wheel - wheel_rad)
            x += vx * math.cos(yaw) * dt
            y += vx * math.sin(yaw) * dt
            yaw = wrap(yaw + vx * math.tan(wheel_rad) / plant_wheelbase * dt)

    rmse = float(np.sqrt(np.mean(np.square(ey_list)))) if ey_list else float('nan')
    max_ey = float(np.max(np.abs(ey_list))) if ey_list else float('nan')
    mean_ms = float(np.mean(solve_ms)) if solve_ms else float('nan')
    p95_ms = float(np.percentile(solve_ms, 95)) if solve_ms else float('nan')
    return dict(
        path=route.file.name,
        delay=delay,
        comp=delay_compensation_mode,
        reason=reason,
        steps=len(ey_list),
        rmse_m=rmse,
        max_ey_m=max_ey,
        mean_solve_ms=mean_ms,
        p95_solve_ms=p95_ms,
    )


def main(args=None):
    parser = argparse.ArgumentParser(description='Realistic steering-lag simulation for mpc.')
    parser.add_argument('--paths', nargs='+', default=['4s.yaml', '1lane.yaml', '5right.yaml', '6tanh.yaml'])
    parser.add_argument('--all-paths', action='store_true', help='Simulate all 6 standard RLcar routes.')
    parser.add_argument('--delay', default='0,0,0,0', help='ho1,ho2,hi1,hi2 delay steps.')
    parser.add_argument('--comp', default='none', choices=('none', 'odom_age'))
    parser.add_argument('--plant-tau', type=float, default=0.22)
    parser.add_argument('--plant-speed', type=float, default=0.47)
    parsed = parser.parse_args(args)

    delay = tuple(int(v) for v in parsed.delay.split(','))
    paths = list(KNOWN_ROUTES) if parsed.all_paths else parsed.paths
    for p in paths:
        res = run_simulation(
            p,
            delay=delay,
            plant_speed=parsed.plant_speed,
            plant_servo_tau_s=parsed.plant_tau,
            delay_compensation_mode=parsed.comp,
        )
        print(
            f"[MPC-SIM] path={res['path']:11s} delay={parsed.delay:7s} comp={res['comp']:8s} "
            f"reason={res['reason']:22s} rmse={res['rmse_m']:.4f} m max={res['max_ey_m']:.4f} m "
            f"solve={res['mean_solve_ms']:.2f}/{res['p95_solve_ms']:.2f} ms"
        )


if __name__ == '__main__':
    main()
