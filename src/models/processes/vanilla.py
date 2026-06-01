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
class VanillaProcess(BaseProcess):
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

    def forward(self, x, t, **additional_inputs):
        result = self.model(x, t, **additional_inputs)
        return result