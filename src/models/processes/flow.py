# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Dict

import torch
import torch.nn as nn
from .. import process
from ..modules.noise import create_noise_generator
from .base_process import BaseProcess


@process
class FlowProcess(BaseProcess):
    def __init__(
        self,
        model: nn.Module,
        sigma_min: float = 1e-6,
        nfe_steps: float = 30,
        prediction_type: str = "v",
        noise_generator: str = "gaussian",
    ):
        super().__init__()
        self.model = model
        self.sigma_min = sigma_min
        self.nfe_steps = nfe_steps
        self.prediction_type = prediction_type
        self.noise_generator = create_noise_generator(noise_generator)

    def prepare_inputs(
        self,
        x1: torch.Tensor,
        data: Dict[str, torch.Tensor],
    ) -> [torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        function to prepare the inputs for the model
        Args:
            x1: the clean motion; B x T x F
            data: the data for the model including conditioning info
        Returns:
            x0: the pure noise sequence; B x T x F
            xt: the noisy motion conditioned on the noising time step t; B x T x F
            t: the time step B x 1 x 1
            model_inputs: the conditioning data for the model
        """
        # x0 = torch.randn_like(x1)
        x0 = self.noise_generator(x1.shape).to(x1.device)
        t_shape = [x0.shape[0]] + [1 for _ in range(len(x0.shape[1:]))]  # B X 1 X 1
        t = torch.rand(t_shape, device=x0.device)
        xt = (1 - (1 - self.sigma_min) * t) * x0 + t * x1
        model_inputs = self.model.prepare_cond(data, x1.shape[1])
        return x0, xt, t, model_inputs

    def func_eval_for_solver(self, x, x0, t, cond):
        # assuming we are predicicting v
        t = torch.ones(x.shape[0], device=x.device) * t
        v = self.model(x, t, **cond)
        if isinstance(v, list):
            v = v[1]
        # if x1 prediction, we need to compute v from predicted x1 and x0
        if self.prediction_type == "x1":
            v = v - (1 - self.sigma_min) * x0
        return v

    def midpoint_solver(self, shape, cond, device):
        self.model.eval()
        x0 = self.noise_generator(shape).to(device)
        dt = 1.0 / self.nfe_steps
        ts = torch.linspace(0, 1, self.nfe_steps + 1)[:-1]
        x = x0
        for t in ts:
            # inner function evaluation
            v = self.func_eval_for_solver(x, x0, t, cond)
            y = x + dt / 2 * v
            # outer function evaluation
            v = self.func_eval_for_solver(y, x0, t + dt / 2, cond)
            x = x + dt * v

        return x

    def forward(self, xt, t, **additional_inputs):
        result = self.model(xt, t, **additional_inputs)
        return result