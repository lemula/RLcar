"""Verify ADMM box+slew QP solver accuracy, constraints, and optimality."""
import numpy as np
import pytest
from scipy.optimize import minimize

from mpc.controller import build_difference_matrix, solve_box_slew_qp


def test_admm_matches_scipy_slsqp_on_constrained_qp():
    rng = np.random.default_rng(42)
    n = 15
    A = rng.normal(size=(n, n))
    H = A.T @ A + 2.0 * np.eye(n)
    f = rng.normal(size=n) * 3.0
    u_prev = 0.12
    u_max = 0.35
    du_max = 0.02

    D = build_difference_matrix(n)
    CtC = np.eye(n) + D.T @ D

    u_admm, iters, r_prim = solve_box_slew_qp(
        H, f, u_prev=u_prev, u_max=u_max, du_max=du_max, D=D, CtC=CtC,
        rho=20.0, max_iter=200, tol=1e-7,
    )
    assert iters <= 200
    assert r_prim < 1e-5
    assert np.all(np.abs(u_admm) <= u_max + 1e-9)
    diffs = np.diff(np.r_[u_prev, u_admm])
    assert np.all(np.abs(diffs) <= du_max + 1e-9)

    # Compare objective against scipy SLSQP reference
    def obj(u):
        return 0.5 * float(u @ H @ u) + float(f @ u)

    def jac(u):
        return H @ u + f

    cons = [
        {'type': 'ineq', 'fun': lambda u, k=k: du_max - abs(u[k] - (u_prev if k == 0 else u[k - 1]))}
        for k in range(n)
    ]
    res = minimize(
        obj,
        np.full(n, u_prev),
        jac=jac,
        bounds=[(-u_max, u_max)] * n,
        constraints=cons,
        method='SLSQP',
        options={'ftol': 1e-12, 'maxiter': 500},
    )
    assert res.success
    assert obj(u_admm) <= obj(res.x) + 1e-5
    assert np.max(np.abs(u_admm - res.x)) < 1e-3
