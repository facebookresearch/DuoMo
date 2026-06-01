# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

from tqdm import tqdm

import torch
import torch.nn as nn
from scipy.stats import truncnorm
from ...utils.enums import DataType, FeatName


def create_noise_generator(model_name: str, **kwargs) -> nn.Module:
    """helper method to instantiate noise generator depending on name"""
    if model_name == "gaussian":
        noise_generator = GaussianNoiseGenerator()
    else:
        raise Exception(
            f"noise generator must be gaussian or frequency but is {model_name}"
        )
    return noise_generator


def sample_truncated_gaussian(
    upper_bound: int, size: int, mean: float = 0, std_dev: float = 200
):
    """
    sample the gaussian distribution defined by mean/std, with specified upper/lower
    bounds of the gaussian
    Args:
        upper_bound: the upper bound of the sampled values to be truncated
        size: the number of samples to be sampled
        mean: the mean of the gaussian distribution
        std_dev: the standard deviation of the gaussian distribution
    """
    # Define the lower and upper bounds for truncation
    lower_bound = 0
    # Calculate the truncated normal distribution parameters
    a = (lower_bound - mean) / std_dev
    b = (upper_bound - mean) / std_dev
    # Function to sample from a truncated Gaussian distribution
    truncated_normal = truncnorm(a, b, loc=mean, scale=std_dev)
    # Generate truncated Gaussian-distributed samples
    samples = truncated_normal.rvs(size=size).astype(int)
    return samples


class GaussianNoiseGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("dummy", torch.zeros(0))

    def estimate(self, dataset):
        pass

    def forward(self, shape, truncated=False):
        if truncated:
            noise = torch.empty(shape, device=self.dummy.device)
            noise = torch.nn.init.trunc_normal_(noise, a=-1, b=1)
        else:
            noise = torch.randn(shape, device=self.dummy.device)

        return noise