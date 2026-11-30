# Origin: pytorch/vision, torchvision/transforms/functional.py and torchvision/transforms/_functional_tensor.py at v0.29.2.
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) Soumith Chintala 2016, see LICENSE-torchvision.
"""Array operations shared by imaging and calibration code."""

from __future__ import annotations

import math

import torch
from torch.nn.functional import grid_sample


def rotate_nearest(image: torch.Tensor, angle: float) -> torch.Tensor:
    """Rotate the last two axes counter-clockwise by `angle` degrees.

    The rotation turns about the image centre. Each output pixel takes the
    value of the nearest input pixel, and pixels that come from outside the
    input are zero. The result has the shape and dtype of `image`.

    Parameters
    ----------
    image
        Images of shape `(channels, height, width)` or
        `(batch, channels, height, width)`.
    """
    dtype = image.dtype if image.is_floating_point() else torch.float32
    rotation = math.radians(-angle)
    cos, sin = math.cos(rotation), math.sin(rotation)
    theta = torch.tensor(
        [cos, sin, 0.0, -sin, cos, 0.0], dtype=dtype, device=image.device
    ).reshape(1, 2, 3)

    height, width = image.shape[-2:]
    grid = torch.empty(1, height, width, 3, dtype=dtype, device=image.device)
    x = torch.linspace(
        -width * 0.5 + 0.5, width * 0.5 + 0.5 - 1, steps=width, device=image.device
    )
    y = torch.linspace(
        -height * 0.5 + 0.5, height * 0.5 + 0.5 - 1, steps=height, device=image.device
    )
    grid[..., 0].copy_(x)
    grid[..., 1].copy_(y.unsqueeze_(-1))
    grid[..., 2].fill_(1)
    scale = torch.tensor([0.5 * width, 0.5 * height], dtype=dtype, device=image.device)
    grid = grid.view(1, height * width, 3).bmm(theta.transpose(1, 2) / scale)

    batch = (image.unsqueeze(0) if image.ndim < 4 else image).to(dtype)
    rotated = grid_sample(
        batch,
        grid.view(1, height, width, 2).expand(batch.shape[0], -1, -1, -1),
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )
    # nearest sampling copies input values, so integers survive the float round trip
    return (rotated.squeeze(0) if image.ndim < 4 else rotated).to(image.dtype)
