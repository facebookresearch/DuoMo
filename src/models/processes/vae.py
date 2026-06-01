# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Dict

import torch
import torch.nn as nn
from .. import process
from .base_process import BaseProcess


@process
class VAEProcess(BaseProcess):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def prepare_inputs(
        self,
        gt: torch.Tensor,
        data: Dict[str, torch.Tensor],
    ):
        model_inputs = self.model.prepare_cond(data, gt.shape[1])
        return model_inputs

    def encode(
        self,
        x,
        return_latent_loss: bool = False,
        training: bool = True,
        **additional_inputs
    ):
        """pass forward function to the model"""
        return self.model.model.encode(
            x, return_latent_loss=return_latent_loss, **additional_inputs
        )

    def decode(self, x, L: int, **additional_inputs):
        """pass forward function to the model"""
        return self.model.model.decode(x, L=L, **additional_inputs)

    def forward(self, x, t, training: bool = True, **additional_inputs):
        """pass forward function to the model"""
        return self.model(x, t, **additional_inputs)