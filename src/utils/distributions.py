# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Union
import math
import torch


def logit_normal(
    shape: Union[int, List[int]],
    mu: float = 0.0,
    std: float = 1.0,
    eps: float = 1e-6,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Sample from a logit-normal distribution.
    Args:
        shape: Shape of the output tensor.
        mu: Mean of the logit-normal distribution.
        std: Standard deviation of the logit-normal distribution.
    Returns:
        A tensor sampled from a logit-normal distribution.
    """
    x = torch.rand(shape, device=device)
    x = torch.clamp(x, min=eps, max=1 - eps)
    x = mu + std * torch.erfinv(2 * x - 1) * math.sqrt(2)
    x = 1 / (1 + torch.exp(-x))
    return x