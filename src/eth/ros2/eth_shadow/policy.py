"""FP32 port of eth.learning.Student. No training dependencies or device I/O."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .protocol import (DELTA_LIMIT, DT, FEATURES, FORMAT, OBS, PREVIEW_S, SCALE,
                       STEER_LIMIT, WINDOW)

STUDENT_SHA = '71fbb432375eb19ad02b04b65a1885a5a438628d7c9ea5c41285e65acf45844e'


def model_dir():
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('eth_shadow')) / 'models'


def verify_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('SHA-256 mismatch: ' + path.name)


class Student:
    def __init__(self, folder):
        self.folder = Path(folder)
        meta = json.loads((self.folder / 'deployment.json').read_text())
        verify_file(self.folder / 'interface.json', meta['interface_sha256'])
        info = json.loads((self.folder / 'interface.json').read_text())
        if not (meta['student_sha256'] == info['student_sha256'] == STUDENT_SHA
                and info['format'] == FORMAT and info['features'] == list(FEATURES)
                and info['scale'] == SCALE.tolist() and info['dt_seconds'] == DT
                and info['preview_seconds'] == list(PREVIEW_S)
                and info['delta_limit_deg'] == DELTA_LIMIT and info['steer_limit_deg'] == STEER_LIMIT):
            raise ValueError('ETH contract mismatch')
        self.meta = meta
        file = self.folder / 'student_fp32.npz'
        verify_file(file, meta['weights_sha256'])
        with np.load(file, allow_pickle=False) as data:
            self.w = dict(data)
        if not all(v.dtype == np.float32 and np.isfinite(v).all() for v in self.w.values()):
            raise ValueError('Invalid model parameters')
        self.layers = []
        for i, dilation in enumerate((1, 2, 4)):
            kernel = self.w[f'convs.{i}.weight']
            # Flatten the [time tap, input channel] dimensions in temporal order.
            weight = np.ascontiguousarray(kernel.transpose(2, 1, 0).reshape(-1, 64))
            self.layers.append((dilation, weight, self.w[f'convs.{i}.bias']))

    def linear(self, name, x):
        return self.w[name + '.weight'] @ x + self.w[name + '.bias']

    def predict(self, raw):
        raw = np.asarray(raw, dtype=np.float32)
        if raw.shape != (WINDOW, OBS) or not np.isfinite(raw).all():
            raise ValueError('Expected finite raw 16 x 14 data')
        obs = raw / SCALE
        seq = obs[:-1]
        for d, weight, bias in self.layers:
            padded = np.zeros((len(seq) + 2*d, seq.shape[1]), np.float32)
            padded[2*d:] = seq
            taps = np.concatenate((padded[:-2*d], padded[d:-d], seq), axis=1)
            seq = np.maximum(0, taps @ weight + bias)
        w = self.w
        inputs = seq @ w['gru.weight_ih_l0'].T + w['gru.bias_ih_l0']
        h = np.zeros(64, np.float32)
        for row in inputs:
            hidden = w['gru.weight_hh_l0'] @ h + w['gru.bias_hh_l0']
            gates = row[:128] + hidden[:128]
            rz = 1 / (1 + np.exp(-np.clip(gates, -80, 80)))
            candidate = np.tanh(row[128:] + rz[:64] * hidden[128:])
            h = candidate + rz[64:] * (h - candidate)
        x = np.concatenate((obs[-1], self.linear('encoder', h)))
        for layer in ('actor.0', 'actor.2', 'actor.4'):
            x = np.tanh(self.linear(layer, x))
        delta = float(x[0]) * DELTA_LIMIT
        if not np.isfinite(delta):
            raise FloatingPointError('Invalid ETH output')
        return delta


def replay(folder):
    policy = Student(folder)
    path = policy.folder / 'replay.npz'
    verify_file(path, policy.meta['replay_sha256'])
    with np.load(path, allow_pickle=False) as data:
        raw, expected, ids = data['raw'], data['expected'], data['case_id']
    dt, errors = [], []
    for x, y in zip(raw, expected, strict=True):
        start = perf_counter()
        prediction = policy.predict(x)
        dt.append(1000 * (perf_counter() - start))
        errors.append(abs(prediction - float(y)))
    if (set(ids) != set(range(84)) or len(errors) != policy.meta['windows']
            or not np.isfinite(errors).all() or max(errors) >= 1e-4):
        raise RuntimeError('Replay failed')
    return dict(cases=len(set(ids)), windows=len(errors), max_error_deg=max(errors),
                p50_ms=float(np.median(dt)), p99_ms=float(np.percentile(dt, 99)), max_ms=max(dt))


def main():
    print(json.dumps(replay(model_dir()), indent=2))
