import math
from pathlib import Path
from typing import Dict

import numpy as np

from .common import wrap_to_pi


SUPPORTED_SCENE_IDS = tuple(range(1, 8))
SCENE1_LENGTH = 580.0
TRACK_FILES = {
    5: "01_sepang.csv",
    6: "02_mexico_city.csv",
    7: "03_catalunya.csv",
}


def generate_trajectory(scene_id: int = 1, x_res: float = 0.1, **kwargs: float) -> Dict[str, np.ndarray]:
    car_params = {"speed": 25.0, "wheelbase": 2.70, "delta_max": math.radians(6.0)}
    car_params.update({key: kwargs[key] for key in ("speed", "wheelbase", "delta_max") if key in kwargs})

    if scene_id == 1:
        params = {"x_cycle": SCENE1_LENGTH / 2, "amplitude": 5.5, "cycle_num": 2.0}
        params.update(kwargs)
        ref_x, ref_y = gen_truck_sin(x_res, params["x_cycle"], params["amplitude"], int(params["cycle_num"]))
        mapyaw, curv = traj_postproc(ref_x, ref_y)
    elif scene_id == 2:
        params = {
            "pre": 40.0,
            "up_trans": 60.0,
            "top_hold": 30.0,
            "down_trans": 120.0,
            "bottom_hold": 30.0,
            "return_trans": 60.0,
            "post": 100.0,
            "amplitude": 4.0,
        }
        params.update(kwargs)
        ref_x, ref_y = gen_smooth_double_shift(
            x_res=x_res,
            pre_length=params["pre"],
            up_transition=params["up_trans"],
            top_hold=params["top_hold"],
            down_transition=params["down_trans"],
            bottom_hold=params["bottom_hold"],
            return_transition=params["return_trans"],
            post_length=params["post"],
            amplitude=params["amplitude"],
        )
        mapyaw, curv = traj_postproc(ref_x, ref_y)
    elif scene_id == 3:
        params = {"size": 360.0}
        params.update(kwargs)
        ref_x, ref_y = gen_closed_figure_eight(x_res, params["size"])
        mapyaw, curv = traj_postproc(ref_x, ref_y)
    elif scene_id == 4:
        ref_x, ref_y, mapyaw, curv = sample_closed_track(complex_loop_points(), x_res)
    elif scene_id in TRACK_FILES:
        track_file = Path(__file__).resolve().parent / "track_xy" / TRACK_FILES[scene_id]
        points = np.loadtxt(track_file, delimiter=",", skiprows=1, usecols=(0, 1))
        ref_x, ref_y, mapyaw, curv = sample_closed_track(points, x_res)
    else:
        raise ValueError("scene_id must be 1/2/3/4/5/6/7")

    limit_check = check_vehicle_limits(curv, car_params)
    ds = np.hypot(np.diff(ref_x), np.diff(ref_y))
    s = np.concatenate(([0.0], np.cumsum(ds)))
    return {"x": ref_x, "y": ref_y, "yaw": mapyaw, "curvature": curv, "s": s, "limit_check": limit_check}


def gen_truck_sin(x_res: float, x_cycle: float, amplitude: float, cycle_num: int) -> tuple[np.ndarray, np.ndarray]:
    x_max = cycle_num * x_cycle
    ref_x = np.arange(0.0, x_max + x_res, x_res)
    ref_y = amplitude * np.sin(2.0 * math.pi * ref_x / x_cycle)
    return ref_x, ref_y


def gen_closed_figure_eight(ds: float, size: float) -> tuple[np.ndarray, np.ndarray]:
    t_candidates = np.linspace(-math.pi, math.pi, 5000, endpoint=False)
    x_candidates = size * np.cos(t_candidates) / (1.0 + np.sin(t_candidates) ** 2)
    y_candidates = size * np.sin(t_candidates) * np.cos(t_candidates) / (1.0 + np.sin(t_candidates) ** 2)
    dx_candidates = np.gradient(x_candidates, t_candidates)
    dy_candidates = np.gradient(y_candidates, t_candidates)
    heading_candidates = np.arctan2(dy_candidates, dx_candidates)
    heading_error = np.abs(np.array([wrap_to_pi(val) for val in heading_candidates]))
    start_idx = int(np.argmin(np.where(dx_candidates > 0.0, heading_error, np.inf)))
    t_start = float(t_candidates[start_idx])

    t = np.linspace(t_start, t_start + 2.0 * math.pi, 10000, endpoint=False)
    x = size * np.cos(t) / (1.0 + np.sin(t) ** 2)
    y = size * np.sin(t) * np.cos(t) / (1.0 + np.sin(t) ** 2)
    x = x - x[0]
    y = -(y - y[0])
    return resample_polyline(x, y, ds)


def gen_smooth_double_shift(
    x_res: float,
    pre_length: float,
    up_transition: float,
    top_hold: float,
    down_transition: float,
    bottom_hold: float,
    return_transition: float,
    post_length: float,
    amplitude: float,
) -> tuple[np.ndarray, np.ndarray]:
    total_length = pre_length + up_transition + top_hold + down_transition + bottom_hold + return_transition + post_length
    ref_x = np.arange(0.0, total_length + x_res, x_res)
    ref_y = np.zeros_like(ref_x)

    x1 = pre_length
    x2 = x1 + up_transition
    x3 = x2 + top_hold
    x4 = x3 + down_transition
    x5 = x4 + bottom_hold
    x6 = x5 + return_transition

    for i, xval in enumerate(ref_x):
        if xval < x1:
            ref_y[i] = 0.0
        elif xval < x2:
            s = (xval - x1) / up_transition
            ref_y[i] = 0.5 * amplitude * (1.0 - math.cos(math.pi * s))
        elif xval < x3:
            ref_y[i] = amplitude
        elif xval < x4:
            s = (xval - x3) / down_transition
            ref_y[i] = amplitude - amplitude * (1.0 - math.cos(math.pi * s))
        elif xval < x5:
            ref_y[i] = -amplitude
        elif xval < x6:
            s = (xval - x5) / return_transition
            ref_y[i] = -0.5 * amplitude * (1.0 + math.cos(math.pi * s))
        else:
            ref_y[i] = 0.0
    return ref_x, ref_y


def complex_loop_points() -> np.ndarray:
    # Reuse the control points and smoothing of the supplied Scene 8 preview.
    control = np.array([
        (-150, 0), (-150, 105), (-90, 122), (40, 115), (115, 70),
        (165, 55), (195, 120), (270, 125), (305, 70), (290, -25),
        (270, -145), (220, -190), (60, -192), (-110, -188), (-155, -140),
        (-155, -55), (-115, -30), (-60, -35), (-35, -110), (30, -115),
        (120, -138), (185, -120), (190, -35), (130, -8), (30, 0),
    ], dtype=float)
    p0 = np.roll(control, 1, axis=0)
    p1 = control
    p2 = np.roll(control, -1, axis=0)
    p3 = np.roll(control, -2, axis=0)
    t = np.linspace(0, 1, 40, endpoint=False)[:, None, None]
    curve = 0.5 * (
        2 * p1 + (-p0 + p2) * t
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
    )
    points = curve.transpose(1, 0, 2).reshape(-1, 2)
    points = np.vstack((points, points[0]))
    x, y = resample_polyline(points[:, 0], points[:, 1], 0.5)
    kernel = np.ones(101) / 101
    axes = []
    for axis in (x[:-1], y[:-1]):
        for _ in range(3):
            axis = np.convolve(np.pad(axis, 50, mode="wrap"), kernel, mode="valid")
        axes.append(axis)
    points = np.column_stack(axes)
    # Start on the nearly horizontal upper stretch.
    upper_stretch = np.flatnonzero((points[:, 0] > -100) & (points[:, 0] < 40))
    start = upper_stretch[np.argmax(points[upper_stretch, 1])]
    return np.roll(points, -int(start), axis=0)


def sample_closed_track(points: np.ndarray, ds: float) -> tuple[np.ndarray, ...]:
    from scipy.interpolate import CubicSpline

    if not math.isfinite(ds) or ds <= 0:
        raise ValueError("x_res must be finite and positive")
    if not np.array_equal(points[0], points[-1]):
        points = np.vstack((points, points[0]))

    chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    spline = CubicSpline(chord, points, bc_type="periodic")
    dense_parameter = np.linspace(0, chord[-1], math.ceil(chord[-1] / 0.25) + 1)
    dense_points = spline(dense_parameter)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense_points, axis=0), axis=1))]
    sample_arc = np.linspace(0, arc[-1], max(3, math.ceil(arc[-1] / ds)) + 1)
    parameter = np.interp(sample_arc, arc, dense_parameter)
    position = spline(parameter) - points[0]
    tangent = spline(parameter, 1)
    acceleration = spline(parameter, 2)

    heading = np.arctan2(tangent[:, 1], tangent[:, 0])
    cos_start, sin_start = math.cos(heading[0]), math.sin(heading[0])
    x = position[:, 0] * cos_start + position[:, 1] * sin_start
    y = -position[:, 0] * sin_start + position[:, 1] * cos_start
    yaw = (heading - heading[0] + np.pi) % (2 * np.pi) - np.pi
    curvature = (
        (tangent[:, 0] * acceleration[:, 1] - tangent[:, 1] * acceleration[:, 0])
        / np.linalg.norm(tangent, axis=1) ** 3
    )
    return x, y, yaw, curvature


def resample_polyline(x: np.ndarray, y: np.ndarray, ds: float):
    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    sample_s = np.arange(0.0, s[-1] + ds, ds)
    return np.interp(sample_s, s, x), np.interp(sample_s, s, y)


def traj_postproc(ref_x: np.ndarray, ref_y: np.ndarray):
    dx = np.gradient(ref_x)
    dy = np.gradient(ref_y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    mapyaw = np.arctan2(dy, dx)
    den = np.power(dx * dx + dy * dy, 1.5)
    curv = (dx * ddy - dy * ddx) / np.maximum(den, 1e-9)
    if mapyaw.size > 1:
        mapyaw[0] = mapyaw[1]
        curv[0] = curv[1]
    mapyaw = np.array([wrap_to_pi(val) for val in mapyaw])
    return mapyaw, curv


def check_vehicle_limits(curv: np.ndarray, vehicle_params: Dict[str, float]) -> Dict[str, float]:
    curv_max = float(np.max(np.abs(curv)))
    wheelbase = float(vehicle_params["wheelbase"])
    delta_max = float(vehicle_params["delta_max"])
    speed = float(vehicle_params["speed"])
    delta_req_max = math.atan(wheelbase * curv_max)
    ay_max = speed * speed * curv_max
    rmin = 1.0 / max(curv_max, 1e-9)
    exceeds = delta_req_max > delta_max
    print(f"--- Car limit check (v={speed:.1f}, L={wheelbase:.2f}m, delta_max={math.degrees(delta_max):.2f}deg) ---")
    print(f"max|curv| = {curv_max:.6f} 1/m (Rmin={rmin:.1f} m)")
    print(f"required max|delta| = {math.degrees(delta_req_max):.2f} deg")
    print(f"approx max ay = {ay_max:.3f}")
    print("warning: required steering exceeds current steering limit assumption" if exceeds else "reference curvature is within the steering limit assumption")
    return {
        "curv_max": curv_max,
        "rmin": rmin,
        "delta_req_max": delta_req_max,
        "delta_max": delta_max,
        "ay_max": ay_max,
        "within_limit": 0.0 if exceeds else 1.0,
    }
