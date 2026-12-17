"""Pure NumPy FP32 runtime for ETH V3 gated fusion with selectable base controllers."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import numpy as np

from .base_controllers import (
    BaseController,
    BaseState,
    MpcBaseController,
    PidConfig,
    PurePursuitConfig,
    create_base_controller,
)
from .guide import design
from .route import Route

DT = 0.05
LIMIT = math.degrees(0.4)
HISTORY = (1, 4, 8, 12, 16, 21, 26, 31)
PREVIEW = np.arange(25) * 0.2
STEP_LIMIT_NORM = float(5.0 / LIMIT)
VALID_MODEL_SPEEDS = (0.45, 0.75)
GATE_MODES = ('mix', 'base', 'mpc', 'eth', 'half')

SHAPES = {
    'mpc': (2, 41),
    'eth.inp.weight': (144, 41),
    'eth.inp.bias': (144,),
    'eth.rec.weight': (144, 48),
    'eth.out.weight': (1, 48),
    'eth.direct.weight': (1, 37),
    'anchor.inp.weight': (144, 41),
    'anchor.inp.bias': (144,),
    'anchor.rec.weight': (144, 48),
    'anchor.out.weight': (1, 48),
    'anchor.direct.weight': (1, 37),
    'bias_preview.weight': (1, 13),
    'encoder.weight_ih': (72, 66),
    'encoder.weight_hh': (72, 24),
    'encoder.bias_ih': (72,),
    'encoder.bias_hh': (72,),
    'gate.0.weight': (32, 24),
    'gate.0.bias': (32,),
    'gate.2.weight': (1, 32),
    'gate.2.bias': (1,),
    'threshold': (),
}


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def default_model_dir() -> Path:
    try:
        share = Path(get_package_share_directory('eth_mpc_gate')) / 'models' / 'v3_strong'
        if (share / 'fusion_fp32.npz').is_file():
            return share
    except Exception:
        pass
    local = Path(__file__).resolve().parent.parent / 'models' / 'v3_strong'
    if (local / 'fusion_fp32.npz').is_file():
        return local
    raise FileNotFoundError('Could not locate eth_mpc_gate v3_strong model directory')


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _bound(raw: float, prev: float) -> float:
    return float(np.clip(prev + np.clip(raw - prev, -STEP_LIMIT_NORM, STEP_LIMIT_NORM), -1.0, 1.0))


def build_features(y, heading, rate, wheel_deg, speed, curves, target_speed, tick, standing, sent_hist):
    """Exact port of controller/policy.py features()."""
    frame = [y / 0.20, heading / 0.22, rate / (0.6 * target_speed), wheel_deg / LIMIT]
    stand = min(20, standing + int(speed < 0.02))
    x = np.array(
        [
            *frame,
            *(curves / 0.60),
            *(sent_hist[-i] / LIMIT for i in HISTORY),
            (target_speed - 0.6) / 0.15,
            speed / target_speed - 1.0,
            min(tick / 30.0, 1.0),
            stand / 20.0,
        ],
        dtype=np.float32,
    )
    return x.clip(-4.0, 4.0), stand


class FusionNetwork:
    """Pure NumPy FP32 port of controller/hybrid.py Fusion."""

    def __init__(self, weights_path: Path, provenance: dict = None):
        weights_path = Path(weights_path)
        with np.load(weights_path, allow_pickle=False) as data:
            self.w = {k: data[k] for k in data.files}
        if set(self.w) != set(SHAPES):
            missing = sorted(set(SHAPES) - set(self.w))
            extra = sorted(set(self.w) - set(SHAPES))
            raise ValueError(f'Fusion parameter keys differ (missing={missing}, extra={extra})')
        for name, shape in SHAPES.items():
            arr = self.w[name]
            if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f'Invalid fusion parameter {name}: shape={arr.shape}, dtype={arr.dtype}')
        self.threshold = float(self.w['threshold'])
        self.mpc_gains = self.w['mpc'].copy()
        self.weights_sha256 = digest_file(weights_path)
        self.provenance = provenance or {}

    def _run_policy(self, prefix: str, base: np.ndarray, h: np.ndarray):
        odd = base[:37]
        both = np.stack((base, np.concatenate((-odd, base[37:]))))
        w = self.w
        i, j, k = np.split(both @ w[f'{prefix}.inp.weight'].T + w[f'{prefix}.inp.bias'], 3, axis=1)
        a, b, c = np.split(h @ w[f'{prefix}.rec.weight'].T, 3, axis=1)
        z = _sigmoid(i + a)
        n = np.tanh(k + _sigmoid(j + b) * c)
        h_next = (n + z * (h - n)).astype(np.float32)
        pair = h_next @ w[f'{prefix}.out.weight'].T
        target = float((w[f'{prefix}.direct.weight'] @ odd)[0] + pair[0, 0] - pair[1, 0])
        return target, h_next

    def forward(self, x54: np.ndarray, h: np.ndarray, z: np.ndarray, *, base_raw_norm: float = None):
        """Evaluate V1/V2 ETH branches, base controller branch, and V3 recurrent gate."""
        base = x54[:41]
        bias = x54[41:]
        new_h = h[:, :48]
        old_h = h[:, 48:]
        raw, new_h = self._run_policy('eth', base, new_h)
        old, old_h = self._run_policy('anchor', base, old_h)
        h_next = np.concatenate((new_h, old_h), axis=1)
        raw = float(raw + (self.w['bias_preview.weight'] @ bias)[0])
        prev = float(x54[29])
        eth_new = _bound(raw, prev)

        both = base @ self.w['mpc'].T
        mpc_raw = float(both[1] if x54[37] > 0.0 else both[0])
        mpc_u = _bound(mpc_raw, prev)
        base_u = mpc_u if base_raw_norm is None else _bound(float(base_raw_norm), prev)

        # Reflection-invariant gate evidence (66-D)
        gap = base_u - eth_new
        extra = np.array(
            [
                gap * x54[0],
                gap * x54[1],
                gap * x54[2],
                gap * x54[3],
                gap * bias[0],
                gap * bias[4],
                x54[4] * x54[9],
                x54[0] * x54[4],
                abs(gap),
                abs(prev - x54[3]),
                abs(eth_new - prev),
                abs(base_u - prev),
            ],
            dtype=np.float32,
        )
        obs = np.concatenate((np.abs(base[:37]), base[37:], np.abs(bias), extra)).astype(np.float32)

        w = self.w
        gi = obs @ w['encoder.weight_ih'].T + w['encoder.bias_ih']
        gh = z @ w['encoder.weight_hh'].T + w['encoder.bias_hh']
        ri, zi, ni = np.split(gi, 3)
        rh, zh, nh = np.split(gh, 3)
        r = _sigmoid(ri + rh)
        zg = _sigmoid(zi + zh)
        ng = np.tanh(ni + r * nh)
        z_next = ((1.0 - zg) * ng + zg * z).astype(np.float32)

        g0 = z_next @ w['gate.0.weight'].T + w['gate.0.bias']
        g0 = np.where(g0 > 0.0, g0, 0.1 * g0)
        logit = float((g0 @ w['gate.2.weight'].T + w['gate.2.bias'])[0])
        alpha = float(1.0 / (1.0 + math.exp(-logit)))

        thr = self.threshold
        trust = (alpha * alpha) / (alpha * alpha + thr * thr)
        old_bounded = _bound(old, prev)
        eth = old_bounded + trust * (eth_new - old_bounded)
        sent = eth + alpha * (base_u - eth)

        if not (
            math.isfinite(sent)
            and math.isfinite(alpha)
            and np.isfinite(h_next).all()
            and np.isfinite(z_next).all()
        ):
            raise ValueError('Non-finite V3 fusion inference output')
        return sent, h_next, z_next, alpha, trust, base_u, mpc_u, eth, raw


def load_fusion_network(model_dir=None) -> FusionNetwork:
    folder = Path(model_dir).expanduser() if model_dir else default_model_dir()
    meta_path = folder / 'numpy_v3.json'
    npz_path = folder / 'fusion_fp32.npz'
    if not meta_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(f'Missing numpy_v3.json or fusion_fp32.npz in {folder}')
    provenance = json.loads(meta_path.read_text(encoding='utf-8'))
    if digest_file(npz_path) != provenance['fusion_fp32_sha256']:
        raise ValueError('fusion_fp32.npz SHA-256 mismatch')
    for optional_name, key in (('policy.pt', 'policy_pt_sha256'), ('network.ts', 'network_ts_sha256')):
        candidate = folder / optional_name
        if candidate.is_file() and key in provenance:
            if digest_file(candidate) != provenance[key]:
                raise ValueError(f'{optional_name} SHA-256 mismatch')
    return FusionNetwork(npz_path, provenance=provenance)


class GatedController:
    """Stateful V3 gated controller that balances ETH and a runtime-selected base controller."""

    def __init__(
        self,
        network: FusionNetwork,
        route: Route,
        target_speed_mps: float = 0.45,
        *,
        base_controller: str = 'mpc',
        gate_mode: str = 'mix',
        max_output_steering_deg: float = 20.0,
        pp_config: PurePursuitConfig = None,
        pid_config: PidConfig = None,
    ):
        if target_speed_mps not in VALID_MODEL_SPEEDS:
            raise ValueError(f'model_speed_mps must be one of {VALID_MODEL_SPEEDS}, got {target_speed_mps}')
        mode = str(gate_mode).strip().lower()
        if mode not in GATE_MODES:
            raise ValueError(f'gate_mode must be one of {GATE_MODES}, got {gate_mode!r}')
        if not math.isfinite(max_output_steering_deg) or not 0.0 < max_output_steering_deg <= LIMIT:
            raise ValueError(f'max_output_steering_deg must be in (0, {LIMIT:.3f}]')

        self.network = network
        self.route = route
        self.v = float(target_speed_mps)
        self.gate_mode = mode
        self.max_output_steering_deg = float(max_output_steering_deg)
        self.base: BaseController = create_base_controller(
            base_controller,
            mpc_gains=network.mpc_gains,
            pp_config=pp_config,
            pid_config=pid_config,
        )
        ref = dict(s=route.s, curvature=route.curvature)
        self.s, self.d, self.phi, self.progress, self.plan = design(ref, self.v)
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((2, 96), dtype=np.float32)
        self.z = np.zeros((24,), dtype=np.float32)
        self.sent = deque([0.0] * max(HISTORY), maxlen=max(HISTORY))
        self.tick = 0
        self.standing = 0
        self.base.reset()

    def act(
        self,
        *,
        station: float,
        x: float,
        y: float,
        yaw: float,
        ey: float,
        heading: float,
        vx: float,
        vy: float,
        yaw_rate: float,
        wheel_deg: float,
    ):
        """Run one 50 ms step and return (increment_deg, output_target_deg, diagnostics_dict)."""
        angle = float(np.interp(station, self.s, self.phi))
        delta = ey - float(np.interp(station, self.s, self.d))
        guided_station = float(np.interp(station, self.s, self.progress)) + delta * math.sin(angle)
        curves = np.interp(guided_station + PREVIEW * self.v, self.plan['s'], self.plan['curvature'])
        x41, self.standing = build_features(
            delta * math.cos(angle),
            heading - angle,
            yaw_rate,
            wheel_deg,
            vx,
            curves,
            self.v,
            self.tick,
            self.standing,
            self.sent,
        )
        deviation = np.interp(guided_station + PREVIEW[:13] * self.v, self.progress, self.d)
        x54 = np.concatenate((x41, np.clip(deviation / 0.12, -4.0, 4.0).astype(np.float32)))

        base_state = BaseState(
            station_m=station,
            x=x,
            y=y,
            yaw=yaw,
            ey_m=ey,
            heading_rad=heading,
            vx=vx,
            vy=vy,
            yaw_rate=yaw_rate,
            wheel_deg=wheel_deg,
            base_features=x41,
            guided_s=self.s,
            guided_d=self.d,
            guided_phi=self.phi,
        )
        if isinstance(self.base, MpcBaseController):
            base_raw_deg = self.base.compute_raw_deg(base_state, self.route)
            base_raw_norm = None  # Use exact internal MPC path inside FusionNetwork
        else:
            base_raw_deg = self.base.compute_raw_deg(base_state, self.route)
            base_raw_norm = base_raw_deg / LIMIT

        _, self.h, self.z, gate_alpha, trust, base_u, mpc_u, eth_u, _ = self.network.forward(
            x54, self.h, self.z, base_raw_norm=base_raw_norm
        )

        alpha_eff = {
            'mix': gate_alpha,
            'base': 1.0,
            'mpc': 1.0,
            'eth': 0.0,
            'half': 0.5,
        }[self.gate_mode]

        base_deg = base_u * LIMIT
        mpc_deg = mpc_u * LIMIT
        eth_deg = eth_u * LIMIT
        prev = self.sent[-1]
        du = float(np.clip(alpha_eff * base_deg + (1.0 - alpha_eff) * eth_deg - prev, -5.0, 5.0))
        fused_deg = max(-LIMIT, min(LIMIT, prev + du))
        self.sent.append(fused_deg)
        self.tick += 1

        output_deg = float(np.clip(fused_deg, -self.max_output_steering_deg, self.max_output_steering_deg))
        info = {
            'base_controller': self.base.name,
            'gate_mode': self.gate_mode,
            'alpha': float(alpha_eff),
            'gate_alpha_raw': float(gate_alpha),
            'eth_update_fraction': float(trust),
            'base_raw_deg': float(base_raw_deg),
            'base_deg': float(base_deg),
            'mpc_deg': float(mpc_deg),
            'eth_deg': float(eth_deg),
            'fused_deg': float(fused_deg),
            'requested_delta_deg': float(fused_deg - prev),
            'physical_target_deg': output_deg,
            'features': x54.tolist(),
        }
        return float(fused_deg - prev), output_deg, info
