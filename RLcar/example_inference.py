"""Synthetic offline inference only; this script has no vehicle connection."""

import argparse
import json

import torch

from residual_RL import ObservationHistory, ResidualPolicy
from residual_RL.inference import DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = ResidualPolicy(args.model_dir, device=args.device)
    history = ObservationHistory(policy.window_len)
    # Replace these synthetic values with the signals from your own data pipeline.
    obs = history.step(
        heading_error_rad=.02, preview_error_m=.03,
        reference_curvature_per_m=0., sent_control_rad=0.,
        previous_residual_rad=0., speed_mps=.45,
        yaw_rate_radps=0., base_command_rad=0.,
    )
    print(json.dumps({"observation_shape": list(obs.shape),
                      "normalized_residual_target": policy.predict(obs),
                      "output_semantics": policy.config["output_semantics"]}, indent=2))


if __name__ == "__main__":
    main()
