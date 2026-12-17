"""Constrained LTV kinematic-bicycle + first-order steering-lag MPC with ADMM QP solver.

All internal angles are in RADIANS with left-turn-positive convention.
The ROS boundary converts to RLcar command sign (steering_sign = -1.0).
"""
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .route import Route


@dataclass(frozen=True)
class MpcConfig:
    control_dt: float = 0.05
    horizon: int = 25
    wheelbase: float = 0.51
    min_prediction_speed: float = 0.35
    nominal_speed_mps: float = 0.47
    actuator_tau_s: float = 0.20
    use_wheel_feedback: bool = True
    max_steering_deg: float = 20.0
    max_steering_rate_radps: float = 0.40
    q_ey: float = 45.0
    q_epsi: float = 12.0
    q_delta_ref: float = 0.5
    r_delta: float = 0.1
    r_ddelta: float = 25.0
    terminal_scale: float = 3.0
    admm_rho: float = 20.0
    admm_max_iter: int = 80
    admm_tol: float = 1.0e-5

    def validate(self) -> None:
        floats = (
            self.control_dt,
            self.wheelbase,
            self.min_prediction_speed,
            self.nominal_speed_mps,
            self.actuator_tau_s,
            self.max_steering_deg,
            self.max_steering_rate_radps,
            self.q_ey,
            self.q_epsi,
            self.q_delta_ref,
            self.r_delta,
            self.r_ddelta,
            self.terminal_scale,
            self.admm_rho,
            self.admm_tol,
        )
        if not all(math.isfinite(v) for v in floats):
            raise ValueError('MpcConfig parameters must be finite')
        if self.control_dt <= 0.0 or self.horizon < 3 or self.horizon > 100:
            raise ValueError('invalid control_dt or horizon (must be 3..100)')
        if self.wheelbase <= 0.0 or self.min_prediction_speed <= 0.0:
            raise ValueError('wheelbase and min_prediction_speed must be positive')
        if self.actuator_tau_s < 0.0:
            raise ValueError('actuator_tau_s must be nonnegative')
        if not 0.0 < self.max_steering_deg <= 35.0 or self.max_steering_rate_radps <= 0.0:
            raise ValueError('invalid steering limits')
        if (
            self.q_ey < 0.0
            or self.q_epsi < 0.0
            or self.q_delta_ref < 0.0
            or self.r_delta < 0.0
            or self.r_ddelta <= 0.0
            or self.terminal_scale < 1.0
        ):
            raise ValueError('invalid MPC cost weights')
        if self.admm_rho <= 0.0 or self.admm_max_iter < 5 or self.admm_tol <= 0.0:
            raise ValueError('invalid ADMM parameters')

    @property
    def max_steering_rad(self) -> float:
        return math.radians(self.max_steering_deg)

    @property
    def max_step_rad(self) -> float:
        return self.max_steering_rate_radps * self.control_dt


@dataclass(frozen=True)
class MpcResult:
    steering_rad: float
    steering_deg: float
    delta_steering_deg: float
    feedforward_deg: float
    solve_time_ms: float
    admm_iters: int
    primal_residual: float
    predicted_horizon_deg: np.ndarray


def build_difference_matrix(horizon: int) -> np.ndarray:
    D = np.eye(horizon, dtype=np.float64)
    for k in range(1, horizon):
        D[k, k - 1] = -1.0
    return D


def solve_box_slew_qp(
    H: np.ndarray,
    f: np.ndarray,
    *,
    u_prev: float,
    u_max: float,
    du_max: float,
    D: np.ndarray,
    CtC: np.ndarray,
    rho: float = 20.0,
    max_iter: int = 80,
    tol: float = 1e-5,
    warm_u: np.ndarray = None,
):
    """Solve min 0.5 u^T H u + f^T u  s.t. |u_k| <= u_max and |u_k - u_{k-1}| <= du_max.

    Uses over-relaxed ADMM with Cholesky factorization; strictly feasible for any |u_prev| <= u_max.
    """
    n = H.shape[0]
    u_prev = float(np.clip(u_prev, -u_max, u_max))

    low = np.empty(2 * n, dtype=np.float64)
    high = np.empty(2 * n, dtype=np.float64)
    low[:n] = -u_max
    high[:n] = u_max
    low[n] = u_prev - du_max
    high[n] = u_prev + du_max
    low[n + 1 :] = -du_max
    high[n + 1 :] = du_max

    M = 0.5 * (H + H.T) + rho * CtC + 1e-9 * np.eye(n, dtype=np.float64)
    chol = cho_factor(M, lower=True, check_finite=False)

    if warm_u is not None and warm_u.shape == (n,):
        u = np.clip(warm_u.astype(np.float64, copy=True), -u_max, u_max)
    else:
        u = np.full(n, u_prev, dtype=np.float64)

    Cu = np.empty(2 * n, dtype=np.float64)
    Cu[:n] = u
    Cu[n:] = D @ u
    w = np.clip(Cu, low, high)
    y = np.zeros(2 * n, dtype=np.float64)

    alpha_rel = 1.6
    r_prim = 0.0
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        wy = w - y
        # C^T (w - y) = wy[:n] + D^T wy[n:]
        rhs = -f + rho * (wy[:n] + D.T @ wy[n:])
        u = cho_solve(chol, rhs, check_finite=False)

        Cu[:n] = u
        Cu[n:] = D @ u
        v_hat = alpha_rel * Cu + (1.0 - alpha_rel) * w
        w_new = np.clip(v_hat + y, low, high)
        y += v_hat - w_new

        r_prim = float(np.max(np.abs(Cu - w_new)))
        dw = w_new - w
        r_dual = float(rho * np.max(np.abs(dw[:n] + D.T @ dw[n:])))
        w = w_new
        if r_prim <= tol and r_dual <= tol:
            break

    # Defensive exact projection of first move onto box + slew limits
    u_proj = u.copy()
    prev_val = u_prev
    for k in range(n):
        step = float(np.clip(u_proj[k] - prev_val, -du_max, du_max))
        prev_val = float(np.clip(prev_val + step, -u_max, u_max))
        u_proj[k] = prev_val
    return u_proj, iters, r_prim


class LtvMpcController:
    """Constrained LTV kinematic-bicycle + first-order steering-lag MPC."""

    def __init__(self, config: MpcConfig = None):
        self.config = config or MpcConfig()
        self.config.validate()
        n = self.config.horizon
        self._D = build_difference_matrix(n)
        self._DtD = self._D.T @ self._D
        self._CtC = np.eye(n, dtype=np.float64) + self._DtD
        self._warm_u = None
        self._last_cmd_rad = 0.0

    def reset(self) -> None:
        self._warm_u = None
        self._last_cmd_rad = 0.0

    def solve(
        self,
        *,
        route: Route,
        station_m: float,
        ey_m: float,
        heading_rad: float,
        speed_mps: float,
        wheel_rad: float = None,
        prev_cmd_rad: float = None,
    ) -> MpcResult:
        t0 = time.perf_counter()
        cfg = self.config
        n = cfg.horizon
        dt = cfg.control_dt
        L = cfg.wheelbase
        u_max = cfg.max_steering_rad
        du_max = cfg.max_step_rad

        v_pred = max(cfg.min_prediction_speed, float(speed_mps))
        if speed_mps < 0.10:
            v_pred = max(cfg.min_prediction_speed, cfg.nominal_speed_mps)

        u_prev = self._last_cmd_rad if prev_cmd_rad is None else float(prev_cmd_rad)
        u_prev = float(np.clip(u_prev, -u_max, u_max))

        if cfg.use_wheel_feedback and wheel_rad is not None and math.isfinite(wheel_rad):
            delta_w0 = float(np.clip(wheel_rad, -math.radians(35.0), math.radians(35.0)))
        else:
            delta_w0 = u_prev

        alpha_w = 1.0 if cfg.actuator_tau_s <= 1e-6 else (1.0 - math.exp(-dt / cfg.actuator_tau_s))

        # Preview signed road curvature along horizon midpoints
        s_query = station_m + (np.arange(n, dtype=np.float64) + 0.5) * (v_pred * dt)
        kappa = route.curvature_preview(s_query)
        delta_ref = np.arctan(L * kappa)

        # Build condensed LTV prediction matrices: X_k = x_free[k] + S_k @ u
        # State x_k = [ey_k, epsi_k, delta_w_k]
        x_free = np.zeros((n, 3), dtype=np.float64)
        S = np.zeros((n, 3, n), dtype=np.float64)

        x_cur = np.array([float(ey_m), float(heading_rad), delta_w0], dtype=np.float64)
        S_cur = np.zeros((3, n), dtype=np.float64)

        for k in range(n):
            kk = float(kappa[k])
            dref = float(delta_ref[k])
            g_k = v_pred * (1.0 + (L * kk) ** 2) / L
            one_minus_half = 1.0 - 0.5 * alpha_w

            A_k = np.array(
                [
                    [1.0, v_pred * dt, 0.5 * v_pred * dt * dt * g_k * one_minus_half],
                    [0.0, 1.0, dt * g_k * one_minus_half],
                    [0.0, 0.0, 1.0 - alpha_w],
                ],
                dtype=np.float64,
            )
            B_k = np.array(
                [
                    0.25 * v_pred * dt * dt * g_k * alpha_w,
                    0.5 * dt * g_k * alpha_w,
                    alpha_w,
                ],
                dtype=np.float64,
            )
            d_k = np.array(
                [
                    -0.5 * v_pred * dt * dt * g_k * dref,
                    -dt * g_k * dref,
                    0.0,
                ],
                dtype=np.float64,
            )

            x_cur = A_k @ x_cur + d_k
            S_cur = A_k @ S_cur
            S_cur[:, k] += B_k

            x_free[k] = x_cur
            S[k] = S_cur

        # Assemble quadratic cost 0.5 u^T H u + f^T u
        H = np.zeros((n, n), dtype=np.float64)
        f = np.zeros(n, dtype=np.float64)

        for k in range(n):
            scale = cfg.terminal_scale if k == n - 1 else 1.0
            w_diag = np.array(
                [scale * cfg.q_ey, scale * cfg.q_epsi, cfg.q_delta_ref],
                dtype=np.float64,
            )
            x_target = np.array([0.0, 0.0, float(delta_ref[k])], dtype=np.float64)
            err_free = x_free[k] - x_target
            Sk = S[k]
            WS = w_diag[:, None] * Sk
            H += 2.0 * (Sk.T @ WS)
            f += 2.0 * (WS.T @ err_free)

        # Control regularization around curvature feedforward delta_ref
        H += 2.0 * cfg.r_delta * np.eye(n, dtype=np.float64)
        f += -2.0 * cfg.r_delta * delta_ref

        # Control slew-rate penalty: sum (u_k - u_{k-1})^2 = (D u - e0 u_prev)^T (D u - e0 u_prev)
        H += 2.0 * cfg.r_ddelta * self._DtD
        f[0] += -2.0 * cfg.r_ddelta * u_prev

        # Shift warm start by one step
        warm = None
        if self._warm_u is not None:
            warm = np.empty(n, dtype=np.float64)
            warm[:-1] = self._warm_u[1:]
            warm[-1] = self._warm_u[-1]

        u_opt, iters, r_prim = solve_box_slew_qp(
            H,
            f,
            u_prev=u_prev,
            u_max=u_max,
            du_max=du_max,
            D=self._D,
            CtC=self._CtC,
            rho=cfg.admm_rho,
            max_iter=cfg.admm_max_iter,
            tol=cfg.admm_tol,
            warm_u=warm,
        )

        self._warm_u = u_opt
        cmd_rad = float(u_opt[0])
        delta_deg = math.degrees(cmd_rad - u_prev)
        self._last_cmd_rad = cmd_rad
        solve_ms = (time.perf_counter() - t0) * 1e3

        return MpcResult(
            steering_rad=cmd_rad,
            steering_deg=math.degrees(cmd_rad),
            delta_steering_deg=delta_deg,
            feedforward_deg=math.degrees(float(delta_ref[0])),
            solve_time_ms=solve_ms,
            admm_iters=iters,
            primal_residual=r_prim,
            predicted_horizon_deg=np.degrees(u_opt),
        )
