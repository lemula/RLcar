"""Offline verification CLI: TorchScript parity replay and kinematic multi-base sanity check."""
import argparse
import math
from pathlib import Path

import numpy as np

from .base_controllers import BASE_CONTROLLERS, resolve_base_controller_name
from .control import ControlLoop
from .fusion import DT, GatedController, default_model_dir, load_fusion_network
from .route import Route


def verify_torchscript_parity(model_dir: Path = None) -> dict:
    folder = Path(model_dir) if model_dir else default_model_dir()
    net = load_fusion_network(folder)
    replay_path = folder / 'replay_v3.npz'
    if not replay_path.is_file():
        raise FileNotFoundError(f'Missing {replay_path}')
    with np.load(replay_path, allow_pickle=False) as data:
        max_fused = 0.0
        max_alpha = 0.0
        for v in (0.45, 0.75):
            tag = f'v{int(round(v * 100))}'
            s = data[f'{tag}_s']
            curv = data[f'{tag}_curv']
            packets = data[f'{tag}_packets']
            expected_fused = data[f'{tag}_fused_deg']
            expected_alpha = data[f'{tag}_alpha']

            class _StubRoute:
                pass

            stub = _StubRoute()
            stub.s = s
            stub.curvature = curv
            stub.closed = False
            stub.xy = np.column_stack((s, np.zeros_like(s)))
            stub.yaw = np.zeros_like(s)

            ctrl = GatedController(net, stub, target_speed_mps=v, base_controller='mpc', gate_mode='mix')
            for i, pkt in enumerate(packets):
                u, y, p, rate, wheel, speed = [float(x) for x in pkt]
                _, _, info = ctrl.act(
                    station=u, x=u, y=y, yaw=p, ey=y, heading=p, vx=speed, vy=0.0, yaw_rate=rate, wheel_deg=wheel
                )
                max_fused = max(max_fused, abs(info['fused_deg'] - float(expected_fused[i])))
                max_alpha = max(max_alpha, abs(info['alpha'] - float(expected_alpha[i])))

    if max_fused >= 1e-4 or max_alpha >= 1e-5:
        raise AssertionError(f'Parity drift exceeded limit: fused={max_fused}, alpha={max_alpha}')
    return {
        'weights_sha256': net.weights_sha256,
        'max_abs_fused_deg_diff': max_fused,
        'max_abs_alpha_diff': max_alpha,
    }


def simulate_kinematic(path_file: str, base_controller: str, gate_mode: str = 'mix', delay=(0, 0, 0, 0), speed: float = 0.45):
    route = Route(path_file)
    net = load_fusion_network()
    ctrl = GatedController(net, route, target_speed_mps=speed, base_controller=base_controller, gate_mode=gate_mode)
    loop = ControlLoop(route, ctrl, bounds=delay)
    wheelbase = 0.51
    x = y = yaw = wheel_rad = sent_rad = 0.0
    ey_list = []
    alpha_list = []
    reason = 'timeout'

    max_steps = int(route.s[-1] / max(speed, 0.1) / DT * 2.0) + 80
    for k in range(max_steps):
        vx = 0.0 if not loop.active else speed
        yaw_rate = vx * math.tan(wheel_rad) / wheelbase
        stamp = 10**9 + (k + 1) * int(DT * 1e9)
        sample = (stamp, x, y, yaw, vx, 0.0, yaw_rate, wheel_rad)
        try:
            status, _ = loop.update(sample, sent_rad, enabled=loop.ready, now=k * DT)
        except ValueError as exc:
            reason = str(exc)
            break
        reason = status['reason']
        if reason == 'goal_reached':
            break
        if reason == 'tracking':
            ey_list.append(status['live_ey_m'])
            alpha_list.append(status['alpha'])
            sent_rad = status['raw_steering_rad']
            target_wheel = -sent_rad
            wheel_rad += 0.52 * (target_wheel - wheel_rad)
            x += vx * math.cos(yaw) * DT
            y += vx * math.sin(yaw) * DT
            yaw += vx * math.tan(wheel_rad) / wheelbase * DT

    rmse = float(np.sqrt(np.mean(np.square(ey_list)))) if ey_list else float('nan')
    mean_alpha = float(np.mean(alpha_list)) if alpha_list else float('nan')
    return dict(
        path=route.file.name,
        base_controller=resolve_base_controller_name(base_controller),
        gate_mode=gate_mode,
        reason=reason,
        steps=len(ey_list),
        rmse_m=rmse,
        mean_alpha=mean_alpha,
    )


def main(args=None):
    parser = argparse.ArgumentParser(description='Offline parity and kinematic check for eth_mpc_gate.')
    parser.add_argument('--path', default='4s.yaml', help='Route file to simulate (e.g. 4s.yaml, 1lane.yaml).')
    parser.add_argument(
        '--base',
        nargs='+',
        default=list(BASE_CONTROLLERS),
        help='Base controllers to test (mpc, pure_pursuit/pp, pid).',
    )
    parser.add_argument('--gate-mode', default='mix', choices=('mix', 'base', 'mpc', 'eth', 'half'))
    parser.add_argument('--speed', type=float, default=0.45, choices=(0.45, 0.75))
    parser.add_argument('--delay', default='0,0,0,0', help='ho1,ho2,hi1,hi2 delay steps.')
    parsed = parser.parse_args(args)

    parity = verify_torchscript_parity()
    print(
        f"[PARITY OK] sha256={parity['weights_sha256'][:12]} "
        f"max_fused_diff={parity['max_abs_fused_deg_diff']:.2e} deg "
        f"max_alpha_diff={parity['max_abs_alpha_diff']:.2e}"
    )

    delay = tuple(int(v) for v in parsed.delay.split(','))
    for base in parsed.base:
        res = simulate_kinematic(parsed.path, base, gate_mode=parsed.gate_mode, delay=delay, speed=parsed.speed)
        print(
            f"[SIM] path={res['path']} base={res['base_controller']:12s} mode={res['gate_mode']} "
            f"reason={res['reason']:20s} steps={res['steps']:4d} "
            f"rmse={res['rmse_m']:.4f} m mean_alpha={res['mean_alpha']:.4f}"
        )


if __name__ == '__main__':
    main()
