"""NumPy runtime for the guided eth_1214 TorchScript release."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .guide1214 import design

DEFAULT_MODEL_DIR = '/home/orin24/RLcar/src/eth/ros2/models/eth_1214'
SUPPORTED_ROUTES = ('4s.yaml', '1lane.yaml', '5right.yaml', '6tanh.yaml')

STUDENT_SHA = 'e9f38b9363636ee7663237103cf67cd7e25c186eddc59e8271fc51b0c01c56e0'
SCRIPT_SHA = 'dea0999369121e999974c415e00a5a9a59577cd50c4a0ef64b41fa74b90cabd8'
HISTORY = (1, 4, 8, 12, 16, 21, 26, 31)
PREVIEW = np.arange(25) * .2
LIMIT = math.degrees(.4)
SHAPES = {'inp.weight': (144, 41), 'inp.bias': (144,), 'rec.weight': (144, 48),
          'out.weight': (1, 48), 'direct.weight': (1, 37)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Network:
    def __init__(self, filename):
        with np.load(filename, allow_pickle=False) as data:
            self.w = dict(data)
        if set(self.w) != set(SHAPES):
            raise ValueError('eth_1214 parameter keys differ')
        for name, shape in SHAPES.items():
            a = self.w[name]
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError('Invalid parameter ' + name)

    def __call__(self, x, h):
        odd = x[:37]
        both = np.stack((x, np.concatenate((-odd, x[37:]))))
        w = self.w
        i, j, k = np.split(both @ w['inp.weight'].T + w['inp.bias'], 3, axis=1)
        a, b, c = np.split(h @ w['rec.weight'].T, 3, axis=1)
        def sigmoid(x):
            return 1. / (1. + np.exp(-x))
        z = sigmoid(i + a)
        n = np.tanh(k + sigmoid(j+b)*c)
        state = n + z*(h-n)
        pair = state @ w['out.weight'].T
        target = (w['direct.weight'] @ odd)[0] + pair[0, 0] - pair[1, 0]
        if not math.isfinite(target) or not np.isfinite(state).all():
            raise ValueError('Invalid eth_1214 inference')
        return float(target), state


class GuidedController:
    def __init__(self, network, route, speed):
        if not .45 <= speed <= .75:
            raise ValueError('eth_1214 nominal speed must be within 0.45..0.75 m/s')
        ref = dict(s=route.s, curvature=route.curvature)
        self.s, self.d, self.phi, self.progress, self.ref = design(ref, speed)
        self.network = network
        self.v = speed
        self.reset()

    def reset(self):
        self.h = np.zeros((2, 48), np.float32)
        self.sent = deque([0.] * max(HISTORY), maxlen=max(HISTORY))
        self.tick = self.standing = 0

    def act(self, station, y, heading, rate, wheel, speed):
        angle = np.interp(station, self.s, self.phi)
        delta = y - np.interp(station, self.s, self.d)
        guided_station = np.interp(station, self.s, self.progress) + delta*np.sin(angle)
        curve = np.interp(guided_station + PREVIEW*self.v, self.ref['s'], self.ref['curvature'])
        self.standing = min(20, self.standing + int(speed < .02))
        raw = np.array([delta*np.cos(angle)/.20, (heading-angle)/.22, rate/(.6*self.v), wheel/LIMIT,
                        *(curve/.60), *(self.sent[-i]/LIMIT for i in HISTORY),
                        (self.v-.6)/.15, speed/self.v-1., min(self.tick/30.,1.),
                        self.standing/20.], dtype=np.float32).clip(-4, 4)
        target, self.h = self.network(raw, self.h)
        requested = float(np.clip(target * LIMIT - self.sent[-1], -5., 5.))
        self.sent.append(float(np.clip(self.sent[-1] + requested, -LIMIT, LIMIT)))
        self.tick += 1
        return requested, float(np.clip(self.sent[-1], -20., 20.)), raw


def load_network(folder):
    folder = Path(folder)
    provenance = json.loads((folder/'numpy_1214.json').read_text())
    for name, sha in [('policy.pt', STUDENT_SHA), ('network.ts', SCRIPT_SHA),
                      ('network_fp32.npz', provenance['network_fp32_sha256'])]:
        if digest(folder/name) != sha:
            raise ValueError(f'eth_1214 digest mismatch: {name}')
    return Network(folder/'network_fp32.npz')
