"""C-Class CarSim plant adapter. PPO owns all lateral commands."""

from collections import deque
import math
import re

import numpy as np

from .protocol import (DT, MAX_DELAY, PREVIEW_S, STEER_LIMIT, DelaySchedule, ObservationHistory, frame,
                       received_command, reward_terms, steering_command, tracking_outcome, wrap)


def replace_setting(text, key, value):
    pattern = rf'(?im)^[ \t]*{re.escape(key)}[ \t]+[^\r\n]*$'
    text, count = re.subn(pattern, lambda _: f'{key} {value}', text)
    if count != 1:
        raise ValueError(f'Expected exactly one CarSim {key} setting, found {count}')
    return text


def prepare_run(backend, template, directory, speed, seconds):
    config = template.read_text(encoding='utf-8')
    source_par = backend.CarSimBackend._resolve_input_par_path(str(template))
    if not source_par:
        raise ValueError(f'Missing INPUT in {template}')
    par = (template.parent/source_par).read_text(encoding='utf-8', errors='surrogateescape')
    if 'C-Class, Hatchback' not in par:
        raise ValueError('Expected the CarSim C-Class Hatchback dataset')
    ports = [(role.upper(), name.upper()) for role, name in re.findall(r'(?im)^\s*(IMPORT|EXPORT)[ \t]+(\w+)', par)]
    original = [('IMPORT', name) for name in ('IMP_STEER_L1', 'IMP_STEER_R1', 'IMP_SPEED')]
    original += [('EXPORT', name) for name in ('XO', 'YO', 'BETA', 'YAW', 'AVZ', 'VX', 'VY')]
    with_feedback = [('EXPORT', 'STEER_L1'), ('EXPORT', 'STEER_R1')]
    if ports == original:
        par = replace_setting(par, 'PORTS_EXP', '1,9')
        par = re.sub(r'(?im)^EXPORT[ \t]+Vy[ \t]*$', 'EXPORT Vy\nEXPORT Steer_L1\nEXPORT Steer_R1', par)
    elif ports == original+with_feedback:
        par = replace_setting(par, 'PORTS_EXP', '1,9')
    else:
        raise ValueError(f'Unexpected CarSim input/output order: {ports}')
    par = replace_setting(par, 'SPEED_TARGET_CONSTANT', speed)
    par = replace_setting(par, 'IMPORT IMP_SPEED', f'Replace {speed} ! 1')
    par = replace_setting(par, 'TSTOP', f'{seconds+1:.6f}')
    files = dict(INPUT='input.par', FILEBASE='LastRun', INPUTARCHIVE='LastRun_all.par',
                 ECHO='LastRun_echo.par', FINAL='LastRun_end.par', LOGFILE='LastRun_log.txt',
                 ERDFILE='LastRun.vs')
    for key, name in files.items():
        config = replace_setting(config, key, directory/name)
    config = replace_setting(config, 'SET_MACRO $(OUTPUT_FILE_PREFIX)$', directory/'LastRun')
    config = replace_setting(config, 'PORTS_EXP', '1,9')
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'input.par').write_text(par, encoding='utf-8', errors='surrogateescape')
    local = directory/'simfile.sim'
    local.write_text(config, encoding='utf-8')
    return local


class PathProjection:
    """Continuous arc-length projection restricted to the nearby route segment."""

    def __init__(self, path, heading_weight=6.):
        self.heading_weight = heading_weight
        self.xy = np.column_stack((path['x'], path['y']))
        self.s, self.curvature = path['s'], path['curvature']
        self.vec = np.diff(self.xy, axis=0)
        self.norm2 = np.einsum('ij,ij->i', self.vec, self.vec)
        self.yaw = np.arctan2(self.vec[:, 1], self.vec[:, 0])
        self.station = 0.

    def measure(self, state):
        lo = max(0, int(np.searchsorted(self.s, self.station-2.))-1)
        hi = min(len(self.vec), int(np.searchsorted(self.s, self.station+5., side='right')))
        sl = slice(lo, hi)
        xy = np.array([state.x, state.y])
        ratio = np.clip(np.einsum('ij,ij->i', xy-self.xy[sl], self.vec[sl])
                        /np.maximum(self.norm2[sl], 1e-12), 0., 1.)
        diff = xy-(self.xy[sl]+ratio[:, None]*self.vec[sl])
        heading = wrap(state.yaw-self.yaw[sl])
        score = np.einsum('ij,ij->i', diff, diff)+(self.heading_weight*heading)**2
        i = int(score.argmin())
        j = lo+i
        self.station = float(self.s[j]+ratio[i]*(self.s[j+1]-self.s[j]))
        ey = float(-math.sin(self.yaw[j])*diff[i, 0]+math.cos(self.yaw[j])*diff[i, 1])
        curvature = float((1.-ratio[i])*self.curvature[j]+ratio[i]*self.curvature[j+1])
        return ey, float(heading[i]), curvature

    def preview(self, speed_mps):
        stations = self.station + max(0., speed_mps)*np.asarray(PREVIEW_S)
        return np.interp(stations, self.s, self.curvature)


class CarSim:
    steering_limit = STEER_LIMIT

    def __init__(self, backend, trajectory, template, output, weights):
        self.backend, self.trajectory = backend, trajectory
        self.template, self.output, self.weights = template, output, weights
        self.simfiles, self.paths = {}, {}
        self.plant = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.plant is not None:
            plant, self.plant = self.plant, None
            plant.terminate()

    def reset(self, case):
        self.close()
        self.case = case
        key = case.scene, case.speed_kmh
        if key not in self.paths and case.scene == 0:
            x = np.linspace(0., 400., 4001)
            self.paths[key] = dict(x=x, y=x*0., s=x, yaw=x*0., curvature=x*0.)
        if key not in self.paths:
            self.paths[key] = self.trajectory.generate_trajectory(case.scene, x_res=.1, speed=case.speed_kmh/3.6,
                                                                 wheelbase=2.91, delta_max=math.radians(STEER_LIMIT))
        p = self.paths[key]
        available = p['s'][-1]-case.segment_m
        if available < 0:
            raise ValueError('Requested segment exceeds route length')
        j = max(0, int(np.searchsorted(p['s'], case.start_fraction*available, side='right'))-1)
        self.path_length = case.segment_m or float(p['s'][-1]-p['s'][j])
        seconds = case.seconds or math.ceil(1.25*self.path_length/(case.speed_kmh/3.6)+20)
        self.max_ticks = round(seconds/DT)
        key = case.speed_kmh, seconds
        if key not in self.simfiles:
            self.simfiles[key] = prepare_run(self.backend, self.template, self.output/f'v{key[0]}_t{key[1]}', *key)
        self.plant = self.backend.CarSimBackend(str(self.simfiles[key]), DT, case.speed_kmh,
                                               show_error_dialog=False, steering_feedback=True)
        if not math.isclose(self.plant.plant_dt*self.plant.control_steps, DT, abs_tol=1e-10):
            raise RuntimeError('CarSim integration and control steps do not align')
        initial = self.plant.state()
        if abs(initial.vx-case.speed_kmh) > .5:
            raise RuntimeError(f'Unexpected CarSim initial speed {initial.vx} km/h')
        road_yaw = initial.yaw-case.heading_rad
        theta = road_yaw-p['yaw'][j]
        c, s = math.cos(theta), math.sin(theta)
        x, y = p['x'][j:]-p['x'][j], p['y'][j:]-p['y'][j]
        aligned = dict(x=initial.x+c*x-s*y+case.offset_m*math.sin(road_yaw),
                       y=initial.y+s*x+c*y-case.offset_m*math.cos(road_yaw),
                       s=p['s'][j:]-p['s'][j], curvature=p['curvature'][j:])
        self.projection = PathProjection(aligned)
        self.schedule = DelaySchedule(case)
        self.delays = self.schedule.current
        self.history = ObservationHistory()
        self.sent = deque([0.]*MAX_DELAY, maxlen=MAX_DELAY)
        self.tick, self.last_error = 0, None
        return self._observe(initial)

    def _observe(self, state):
        self.state = state
        ey, heading, _ = self.projection.measure(state)
        curvature = self.projection.preview(state.vx/3.6)
        true = frame(state, ey, heading, curvature, self.last_error, self.sent[0])
        self.last_error = ey, heading
        self.rates = tuple(map(float, true[[1, 3]]))
        self.obs = self.history.push(true, self.delays, self.sent)
        return self.obs

    def step(self, requested):
        station0, ey0 = self.projection.station, self.last_error[0]
        sensor_delay, actuator_delay = self.delays
        sent, delta = steering_command(self.sent[0], requested, self.steering_limit)
        applied = received_command(self.sent, sent, actuator_delay)
        self.sent.appendleft(sent)
        self.plant.set_control(applied, self.case.speed_kmh)
        self.plant.step_control_interval()
        self.tick += 1
        self.delays = self.schedule.advance(self.tick)
        obs = self._observe(self.plant.state())
        ey, heading = self.last_error
        station = self.projection.station
        finished, lost = tracking_outcome(ey, heading, station, self.path_length)
        terminated = lost or finished
        truncated = not terminated and self.tick >= self.max_ticks
        reason = 'finish' if finished else 'tracking_lost' if lost else 'time_limit' if truncated else ''
        terms = reward_terms(self.weights, ey0, ey, heading, *self.rates,
                             delta, station-station0, self.case.speed_kmh/3.6, success=finished, failure=lost)
        reward = sum(terms.values())
        info = dict(time_s=self.tick*DT, x_m=self.state.x, y_m=self.state.y, station_m=station, ey_m=ey,
                    ey_rate_mps=self.rates[0], heading_rate_radps=self.rates[1],
                    heading_rad=heading, speed_kmh=self.state.vx, requested_delta_deg=requested,
                    sent_delta_deg=delta, sent_deg=sent, applied_deg=applied,
                    wheel_feedback_deg=self.state.steering_feedback_deg, sensor_delay=sensor_delay,
                    actuator_delay=actuator_delay, reason=reason, reward=reward,
                    **{f'r_{name}': value for name, value in terms.items()})
        return obs, reward, terminated, truncated, info
