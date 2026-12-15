"""Offline example using a short synthetic path and the exported Actor."""

import argparse
import json
from pathlib import Path

import numpy as np

from sensor_frame import SENSOR_FEATURE_NAMES, SensorFrameEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    from residual_RL import ResidualPolicy

    station = np.linspace(0., 5., 51)
    encoder = SensorFrameEncoder(dict(x=station, y=np.zeros_like(station), s=station,
                                     curvature=np.zeros_like(station)))
    packet = encoder.step(x_m=.025, y_m=.02, yaw_rad=.01, vx_mps=.45, vy_mps=.01,
                          yaw_rate_radps=.02, wheel_feedback_rad=.03)
    policy = ResidualPolicy(args.model_dir)
    history = policy.new_history()
    # This example models a packet delivered at the current tick.
    observation = history.step(packet, previous_sent_deg=0.)
    print(json.dumps({
        "sensor_frame": dict(zip(SENSOR_FEATURE_NAMES, packet.tolist())),
        "observation_shape": list(observation.shape),
        "normalized_residual_target": policy.predict(observation),
    }, indent=2))


if __name__ == "__main__":
    main()
