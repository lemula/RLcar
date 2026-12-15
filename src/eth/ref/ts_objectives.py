# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2021 ETH Zurich, Nikita Rudin
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone ports of the two objectives used from LeggedGym-Ex rsl_rl."""

import torch


def clipped_surrogate(ratio, advantage, clip=.2):
    """PPO._compute_surrogate_loss, without the optional SPO branch."""
    direct = -advantage*ratio
    bounded = -advantage*ratio.clamp(1.-clip, 1.+clip)
    return torch.maximum(direct, bounded).mean()


def history_encoder_loss(student_latent, teacher_latent, scale):
    """PPO_TS._compute_encoder_loss adapted to valid, same-tick labels."""
    # Each DAgger row belongs to a valid pre-step observation, so no padding mask is needed.
    return ((student_latent-teacher_latent.detach())/scale).square().mean()
