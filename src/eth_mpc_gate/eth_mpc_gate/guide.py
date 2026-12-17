"""Geometric reference governor for ETH V3 (pure NumPy port of controller/guide.py)."""
import numpy as np


def design(ref: dict, v: float):
    """Compute signed normal displacement d and guided curvature along reference route."""
    length = float(ref['s'][-1])
    n = max(10, int(np.ceil(length / 0.14)) + 1)
    if n > 600:
        raise ValueError('Use short planning windows for long courses (route length exceeds ~84 m)')
    s = np.linspace(0.0, length, n)
    h = s[1]
    k = np.interp(s, ref['s'], ref['curvature'])
    mid = 0.5 * (k[1:] + k[:-1])
    cap = 0.58 if v > 0.6 else 0.59
    slope = 0.78 / v

    def geom(d):
        dx = 1.0 - mid * (d[..., 1:] + d[..., :-1]) * 0.5
        dy = np.diff(d, axis=-1) / h
        q = np.hypot(dx, dy)
        phi = np.arctan2(dy, dx)
        curv = (k[1:-1] + np.diff(phi, axis=-1) / h) / (0.5 * (q[..., 1:] + q[..., :-1]))
        return q, phi, curv

    def hinge(x):
        return 0.5 * (x + np.sqrt(x * x + 0.00006))

    def residual(d):
        q, phi, curv = geom(d)
        dk = np.diff(curv, axis=-1) / h / q[..., 1:-1]
        return np.concatenate(
            [
                d,
                0.32 * phi,
                6.0 * phi[..., :1],
                0.04 * (curv - k[1:-1]),
                0.044 * dk,
                13.0 * hinge(np.abs(curv) - cap),
                0.45 * hinge(np.abs(dk) - slope),
            ],
            axis=-1,
        )

    d = np.zeros(n)
    basis = np.eye(n)[1:] * 1e-6
    for _ in range(40):
        residuals = residual(d)
        cost = residuals @ residuals
        J = (residual(d + basis) - residuals) / 1e-6
        direction = np.linalg.solve(J @ J.T + np.eye(n - 1) * 0.025, -J @ residuals)
        if np.max(np.abs(direction)) < 1e-5:
            break
        trials = d + np.power(0.5, np.arange(13))[:, None] * np.r_[0.0, direction]
        scores = np.square(residual(trials)).sum(1)
        j = int(np.argmin(scores))
        if scores[j] >= cost:
            break
        d = trials[j]

    q, phi, curv = geom(d)
    length_new = np.r_[0.0, np.cumsum(q * h)]
    return (
        s,
        d,
        np.interp(s, s[1:] - h / 2.0, phi),
        length_new,
        dict(s=length_new, curvature=np.pad(curv, 1, mode='edge')),
    )
