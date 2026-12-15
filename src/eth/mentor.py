"""Simulation-only delay predictor. No path index or future delay enters the labels."""

import math

import numpy as np

from .protocol import DT, PRIV_SCALE, PREVIEW_S, DELTA_LIMIT, STEER_LIMIT


def advice(privileged):
    state = privileged*PRIV_SCALE
    y, _, psi, _, beta, yaw_rate, speed, wheel = map(float, state[:8])
    curvatures = state[8:13]
    queue = state[13:-1]
    delay = int(round(float(state[-1])))
    # Short-horizon C-Class approximation, re-initialized using the measured yaw rate.
    base = 2.94+.0016*speed**2
    dt_speed = DT*speed
    ks = np.interp([i*DT for i in range(delay+1)]+[delay*DT+.15], PREVIEW_S, curvatures)
    for i in range(delay):
        steer = math.radians(float(queue[delay-1-i]))
        k = .5*(ks[i]+ks[i+1])
        rate = yaw_rate+.46*(speed*math.tan(steer)/base-yaw_rate)
        next_beta = beta+.5*((1.40-.006*speed**2)*rate/max(2., speed)-beta)
        next_psi = psi+.5*DT*(rate+yaw_rate)-dt_speed*k
        y += dt_speed*math.sin(.5*(psi+next_psi+beta+next_beta))
        psi, beta, yaw_rate = next_psi, next_beta, rate
    target_k = ks[-1]
    lateral_speed_angle = psi+.55*beta+.45*ks[-2]*(1.40-.006*speed**2)
    target = math.degrees(math.atan(base*target_k))-3.6*y-35.*lateral_speed_angle
    target = min(STEER_LIMIT, max(-STEER_LIMIT, target))
    delta = .43*(target-float(queue[0]))
    return min(DELTA_LIMIT, max(-DELTA_LIMIT, delta))
