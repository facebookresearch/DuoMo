# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from .. import process
from ..modules.noise import create_noise_generator
from .base_process import BaseProcess
from ...utils.distributions import logit_normal


@process
class DiffusionProcess(BaseProcess):
    def __init__(
        self,
        model: nn.Module,
        noise_generator: str = "gaussian",
        prediction_type: str = "x0",  # can be x0 or noise
        diffusion_steps: int = 1000,
        max_beta: float = 0.999,
        zero_terminal_snr: bool = False,
        schedule: str = "cosine",
        forcing: bool = False,
        logit_normal_sample: int = None,
    ):
        super().__init__()
        self.model = model
        self.forcing = forcing
        self.noise_generator = create_noise_generator(noise_generator)
        self.diffusion_steps = diffusion_steps
        self.logit_normal_sample = logit_normal_sample

        self.register_buffer(
            "_prediction_type",
            torch.LongTensor(list(map(ord, prediction_type))),
        )

        # create cosine noise schedule
        if schedule == "cosine":
            beta = torch.zeros(diffusion_steps, dtype=torch.float64)
            cosine_schedule = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
            for i in range(diffusion_steps):
                t1 = i / diffusion_steps
                t2 = (i + 1) / diffusion_steps
                beta[i] = min(1 - cosine_schedule(t2) / cosine_schedule(t1), max_beta)
        elif schedule == "linear":
            scale = 1000 / diffusion_steps
            beta_start = scale * 0.0001
            beta_end = scale * 0.02
            beta = torch.linspace(
                beta_start, beta_end, diffusion_steps, dtype=torch.float64
            )
        if zero_terminal_snr:
            beta = self._enforce_zero_terminal_snr(beta)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        alpha_bar_prev = torch.cat(
            [torch.ones(1, dtype=torch.float64), alpha_bar[:-1]], dim=0
        )
        beta_tilde = beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

        self.register_buffer("_alpha", alpha.float())
        self.register_buffer("_beta", beta.float())
        self.register_buffer("_alpha_bar", alpha_bar.float())
        self.register_buffer("_alpha_bar_prev", alpha_bar_prev.float())
        self.register_buffer("_beta_tilde", beta_tilde.float())

    @staticmethod
    def _enforce_zero_terminal_snr(betas: torch.Tensor) -> torch.Tensor:
        """
        Forcing zero-terminal SNR.
        NOTE: this should be used with v-parameterization
        Args:
            betas: [T,] tensor
        Returns:
            rescaled betas
        """
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_sqrt = alphas_cumprod.sqrt()

        alphas_cumprod_sqrt_0 = alphas_cumprod_sqrt[0].clone()
        alphas_cumprod_sqrt_T = alphas_cumprod_sqrt[-1].clone()

        alphas_cumprod_sqrt -= alphas_cumprod_sqrt_T
        alphas_cumprod_sqrt *= alphas_cumprod_sqrt_0 / (
            alphas_cumprod_sqrt_0 - alphas_cumprod_sqrt_T
        )
        alphas_cumprod = alphas_cumprod_sqrt**2
        alphas = alphas_cumprod[1:] / alphas_cumprod[:-1]
        alphas = torch.cat([alphas_cumprod[0:1], alphas])
        betas = 1.0 - alphas
        return betas

    def _diffuse(self, x0, noise, step):
        """
        :param x0: B x ... tensor containing batch of data
        :param noise: B x .. tensor of same shape conatining sampled noise
        :param step: B-dimensional LongTensor containing a step index between 0 and
            self.steps-1 for each batch element
        """
        if self.forcing:
            # reformat the noise so that it is flattened; easier for constructing alpha
            og_dims = x0.shape
            step = step.reshape((-1))
            x0 = x0.reshape((-1, og_dims[-1]))
            noise = noise.reshape((-1, og_dims[-1]))

        shape = [x0.shape[0]] + [1] * (len(x0.shape) - 1)
        alpha_bar = self.alpha_bar().gather(-1, step).view(shape)
        xt = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * noise

        if self.forcing:
            # reformat back to original shape
            xt = xt.reshape((og_dims))
        return xt

    def _undiffuse(self, xt, noise, step, eps=1e-6):
        """
        :param xt: B x ... tensor containing batch of diffused data
        :param noise: B x .. tensor of same shape conatining sampled noise
        :param step: B-dimensional LongTensor containing a step index between 0 and
            self.steps-1 for each batch element
        """
        if self.forcing:
            # reformat the noise so that it is flattened; easier for constructing alpha
            og_dims = xt.shape
            step = step.reshape((-1))
            xt = xt.reshape((-1, og_dims[-1]))
            noise = noise.reshape((-1, og_dims[-1]))

        shape = [xt.shape[0]] + [1] * (len(xt.shape) - 1)
        alpha_bar = self.alpha_bar().gather(-1, step).view(shape)
        x0 = (xt - torch.sqrt(1.0 - alpha_bar) * noise) / torch.maximum(
            torch.sqrt(alpha_bar), torch.tensor(eps)
        )

        if self.forcing:
            x0 = x0.reshape((og_dims))
        return x0

    def _recover_noise(self, xt, x0, step):
        """
        :param xt: B x ... tensor containing batch of diffused data
        :param x0: B x .. tensor of same shape conatining (predicted) x0
        :param step: B-dimensional LongTensor containing a step index between 0 and
            self.steps-1 for each batch element
        """
        if torch.is_tensor(x0):
            if self.forcing:
                leading_dims = x0.shape
                x0 = x0.reshape((-1, leading_dims[-1]))
                xt = xt.reshape((-1, leading_dims[-1]))
                step = step.reshape((-1))

            shape = [x0.shape[0]] + [1] * (len(x0.shape) - 1)
            alpha_bar = self.alpha_bar().gather(-1, step).view(shape)
            noise = (xt - torch.sqrt(alpha_bar) * x0) / torch.sqrt(1.0 - alpha_bar)

            if self.forcing:
                noise = noise.reshape((leading_dims))
        else:
            shape = [x0[0].shape[0]] + [1] * (len(x0[0].shape) - 1)
            alpha_bar = [self.alpha_bar().gather(-1, s).view(shape) for s in step]
            noise = [
                (curr_xt - torch.sqrt(curr_alpha_bar) * curr_x0)
                / torch.sqrt(1.0 - curr_alpha_bar)
                for curr_xt, curr_x0, curr_alpha_bar in zip(xt, x0, alpha_bar)
            ]
        return noise

    def _get_noise(self, x0: torch.Tensor | torch.Size, 
                   zero_noise=False,
                   truncated_noise=False) -> torch.Tensor:
        """
        get the noise based on the defnition type
        used in both training and testing (just to get the noise)
        """
        # noise is different for each timestep
        if torch.is_tensor(x0):
            noise = self.noise_generator(x0.shape, truncated_noise).to(x0.device)
            # noise = torch.randn_like(x0)  # x0 is a tensor
        else:
            noise = self.noise_generator(x0, truncated_noise)
            # noise = torch.randn(x0)  # x0 is a torch size

        if zero_noise == True:
            noise = torch.zeros_like(noise)
        # if truncated_noise == True:
        #     noise[:,:] = noise[:,[0]]

        return noise

    def _noise_sample(
        self, x0: torch.Tensor | List[torch.Tensor], num_steps: int
    ) -> [torch.Tensor, int]:
        """
        Add noise to x0 according to a random int sampled from [0, num_steps]
        Only applied during training
        Args:
            x0: tensor containing batch of data
            num_steps: max number of diffusion steps
            p_mean: mean of gaussian distribution from which to sample diffusion step
            p_std: std of gaussian distribution from which to sample diffusion step
        """
        if torch.is_tensor(x0):
            noise = self._get_noise(x0)
            ptr = x0
        else:
            noise = [self._get_noise(x) for x in x0]
            ptr = x0[0]

        if torch.is_tensor(x0):
            shape = ptr.shape[0:2] if self.forcing else ptr.shape[0:1]
            # different noise per timestep as well not just per batch, peep the :2
            if self.logit_normal_sample is not None:
                # more probability towards later numbers (aka higher noise)
                normal_idxs = logit_normal(
                    shape, mu=self.logit_normal_sample, device=ptr.device
                )
                step = torch.round(normal_idxs * num_steps).to(torch.int64)
            else:
                step = torch.randint(0, num_steps, shape, device=ptr.device)
            xt = self._diffuse(x0, noise, step)
        else:
            step = [
                torch.randint(0, num_steps, ptr.shape[0:1], device=ptr.device)
                for _ in x0
            ]
            xt = [self._diffuse(x, n, s) for x, n, s in zip(x0, noise, step)]
        return xt, step, noise

    def prepare_inputs(
        self,
        x0: torch.Tensor | List[torch.Tensor],
        data: Dict[str, torch.Tensor],
        steps: int,
        drop_ratio: Optional[float],
    ) -> [torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Prepare the diffusion inputs for the model including the noise and the step
        Args:
            x0: the data to be diffused
            data: Dict[str, torch.Tensor] containing the conditioning data
            steps: number of diffusion steps
            drop_ratio: ratio of data to drop for classifier free guidance
        Returns:
            x0: torch.Tensor which is the clean data
            xt: torch.Tensor which is the noisy data bsed on some sampled step t
            steps: torch.Tensor which is the step t
            noise: torch.Tensor which is the noise added to x0 to get xt
            model_inputs: Dict[str, torch.Tensor] which has the conditioning data to
                feed into the model
        """
        xt, step, noise = self._noise_sample(x0, steps)

        # passing this to the input wrapper model to handle input conditioning
        if getattr(self.model, "prepare_cond", None) is not None:
            L = x0.shape[1] if torch.is_tensor(x0) else min([x.shape[1] for x in x0])
            model_inputs = self.model.prepare_cond(data, L, uncond_ratio=drop_ratio)
        else:
            drop = drop_ratio is not None and np.random.rand() < drop_ratio
            drop = 0 if drop else 1
            model_inputs = {k: v * drop for k, v in data.items()}

        return xt, step, noise, model_inputs

    def forward(self, xt, step, **additional_inputs):
        """
        :param xt: B x ... noisy input tensor
        :param step: B-dimensional LongTensor containing diffusion step index for each
            batch element
        :param additional_inputs: additional input tensors to the model
        :return: B x ... tensor containing either x0 prediction or noise prediction
            (depending on prediction type)
        """
        if isinstance(step, list):
            step = [s.float() / self.steps() for s in step]
        else:
            step = step.float() / self.steps()
        result = self.model(xt, step, **additional_inputs)
        return result

    def prediction_type(self):
        self._prediction_type.cpu()  # prediction type doesn't need to be on GPU
        return "".join(map(chr, self._prediction_type.tolist()))

    def steps(self):
        return self._beta.shape[0]

    def alpha(self):
        return self._alpha

    def beta(self):
        return self._beta

    def alpha_bar(self):
        return self._alpha_bar

    def alpha_bar_prev(self):
        return self._alpha_bar_prev

    def beta_tilde(self):
        return self._beta_tilde

    def ddpm(
        self, shape: Tuple[int], cfg_weight: float = 0.0, **additional_model_inputs
    ):
        """
        :param shape: size of desired output sequence as B x T x D
        :param cfg_weight: classifier-free guidance parameter
        :param additional_inputs: additional input tensors to the model
        :return: B x T x D tensor containing generated result
        """
        device = self.alpha().device
        xt = self._get_noise(shape).to(device)
        steps = torch.linspace(self.steps() - 1, 0, self.steps()).long()

        with torch.no_grad():
            for i, step in enumerate(steps):

                # prepare all quantities
                step_tensor = torch.full(
                    [
                        shape[0],
                    ],
                    fill_value=step,
                    dtype=torch.long,
                    device=xt.device,
                )
                shape = [shape[0]] + [1] * (len(shape) - 1)
                alpha = self.alpha().gather(-1, step_tensor).view(shape)
                alpha_bar = self.alpha_bar().gather(-1, step_tensor).view(shape)
                alpha_bar_prev = (
                    self.alpha_bar_prev().gather(-1, step_tensor).view(shape)
                )
                beta = self.beta().gather(-1, step_tensor).view(shape)
                beta_tilde = self.beta_tilde().gather(-1, step_tensor).view(shape)

                # if cfg is used, forward once with and once without conditioning
                if cfg_weight > 0:
                    # modify model_inputs once at the beginning,
                    # keep this for the full sample loop
                    if i == 0:
                        additional_model_inputs = {
                            k: torch.cat([v, torch.zeros_like(v)], dim=0)
                            for k, v in additional_model_inputs.items()
                        }
                    xt = torch.cat([xt, xt], dim=0)
                    step_tensor = torch.cat([step_tensor, step_tensor], dim=0)

                # forward the model
                if self.prediction_type() == "noise":
                    pred_noise = self.forward(
                        xt, step_tensor, **additional_model_inputs
                    )
                    x0 = self._undiffuse(xt, pred_noise, step_tensor)
                elif self.prediction_type() == "x0":
                    x0 = self.forward(xt, step_tensor, **additional_model_inputs)

                if cfg_weight > 0:
                    x0, x0_uncond = x0.chunk(2, dim=0)
                    x0 = (1 + cfg_weight) * x0 - cfg_weight * x0_uncond
                    xt, _ = xt.chunk(2, dim=0)
                    assert False, "Fix the cfg math"

                # sample next step
                mean_coef1 = torch.sqrt(alpha_bar_prev) * beta / (1.0 - alpha_bar)
                mean_coef2 = (
                    torch.sqrt(alpha) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
                )
                noise = (
                    self._get_noise(x0)
                    if step > 0
                    else torch.zeros(x0.shape, device=x0.device)
                )
                if step > 0:  # add noise unless it's the last step
                    xt = (
                        mean_coef1 * x0
                        + mean_coef2 * xt
                        + torch.sqrt(beta_tilde) * noise
                    )
                else:
                    xt = mean_coef1 * x0 + mean_coef2 * xt

        return xt

    def ddim(
        self,
        shape: Tuple[int] | List[Tuple[int]],
        steps: int = 100,
        eta: float = 0.0,
        cfg_weight: float = 0.0,
        apply_cads: bool = False,
        zero_noise: bool = False,
        truncated_noise: bool = False,
        guidance_fn = None,
        guidance_kwargs = None,
        guidance_scale = 1.0,
        guidance_type = 'x0',
        **additional_model_inputs
    ):
        """
        :param shape: size of desired output sequence as B x T x D
        :param steps: number of diffusion steps for inference process
        :param eta: variance weight for DDIM
        :param cfg_weight: classifier-free guidance parameter
        :param additional_inputs: additional input tensors to the model
        :return: B x T x D tensor containing generated result
        """
        device = self.alpha().device
        if isinstance(shape, list):
            xt = [self._get_noise(s, zero_noise, truncated_noise).to(device) for s in shape]
            B = shape[0][0]
            shape_len = len(shape[0]) - 1
        else:
            xt = self._get_noise(shape, zero_noise, truncated_noise).to(device)
            B = shape[0]
            shape_len = len(shape) - 1

        if self.forcing:
            scheduling_matrix = self._generate_pyramid_scheduling_matrix(
                sampling_steps=steps,
                horizon=shape[1],
            )
            scheduling_matrix = torch.from_numpy(scheduling_matrix).to(device)
            curr_frame = 0  # this will change when we do AR prediction
            ddim_iterations = scheduling_matrix.shape[0] - 1
        else:
            step_curr = torch.linspace(self.steps() - 1, 0, steps + 1)[:-1].long()
            step_next = torch.linspace(self.steps() - 1, 0, steps + 1)[1:].long()
            ddim_iterations = steps
        with torch.no_grad():
            for i in range(ddim_iterations):
                if self.forcing:
                    from_noise_levels = torch.cat(
                        (torch.zeros((curr_frame,)).to(device), scheduling_matrix[i])
                    )[None, :].repeat_interleave(B, axis=0)
                    to_noise_levels = torch.cat(
                        (
                            torch.zeros((curr_frame,)).to(device),
                            scheduling_matrix[i + 1],
                        )
                    )[None, :].repeat_interleave(B, axis=0)
                    leading_dims = from_noise_levels.shape

                    t_curr = from_noise_levels.reshape((-1)).to(torch.long)
                    t_next = to_noise_levels.reshape((-1)).to(torch.long)
                    shape_len -= 1  # accounting for the t dimension already

                    real_steps = torch.linspace(
                        0, self.diffusion_steps - 1, steps=steps + 1, device=device
                    ).long()
                    # NOTE: in the paper they use -1 and stabilize the last one,
                    # i wonder if this changes anything
                    t_curr = real_steps[t_curr]
                    t_next = real_steps[t_next]
                else:
                    from_noise_levels = step_curr[i]
                    to_noise_levels = step_next[i]

                    t_curr = torch.full(
                        [B],
                        fill_value=from_noise_levels,
                        dtype=torch.long,
                        device=device,
                    )
                    t_next = torch.full(
                        [B],
                        fill_value=to_noise_levels,
                        dtype=torch.long,
                        device=device,
                    )
                # get the alphas given the noise schedule
                shape = [t_curr.shape[0]] + [1] * shape_len
                alpha_bar_curr = self.alpha_bar().gather(-1, t_curr).view(shape)
                alpha_bar_next = self.alpha_bar().gather(-1, t_next).view(shape)

                if self.forcing:
                    t_curr = t_curr.reshape((leading_dims))
                    t_next = t_next.reshape((leading_dims))
                    alpha_bar_next = alpha_bar_next.reshape((*leading_dims, -1))

                # variance if eta > 0
                if eta > 0:
                    sigma = (
                        eta
                        * torch.sqrt((1 - alpha_bar_next) / (1 - alpha_bar_curr))
                        * torch.sqrt(1 - alpha_bar_curr / alpha_bar_next)
                    )
                else:
                    sigma = 0

                # if cfg is used, forward once with and once without conditioning
                if cfg_weight > 0:
                    # if we apply cads, need to regenerate additional inputs every time
                    noised_model_inputs = self._prepare_model_inputs(
                        additional_model_inputs,
                        curr_step=step_curr[i].item() if apply_cads else None,
                        total_steps=steps if apply_cads else None,
                        apply_cads=apply_cads,
                    )
                    if isinstance(xt, list):
                        xt = [torch.cat([x, x], dim=0) for x in xt]
                        t_curr = [torch.cat([t_curr, t_curr], dim=0) for _ in xt]
                    else:
                        xt = torch.cat([xt, xt], dim=0)
                        t_curr = torch.cat([t_curr, t_curr], dim=0)
                else:
                    # t_curr = [t_curr for _ in xt]
                    noised_model_inputs = additional_model_inputs

                # forward the model
                if self.prediction_type() == "noise":
                    pred_noise = self.forward(xt, t_curr, **noised_model_inputs)
                    x0 = self._undiffuse(xt, pred_noise, t_curr)
                elif self.prediction_type() == "x0":
                    if guidance_fn is None:
                        x0 = self.forward(xt, t_curr, **noised_model_inputs)
                        pred_noise = self._recover_noise(xt, x0, t_curr)
                
                    # --- GENERAL SCORE GUIDANCE HOOK ---
                    if guidance_fn is not None and guidance_type == 'xt':
                        with torch.enable_grad():
                            xt.requires_grad_(True) 
                            x0 = self.forward(xt, t_curr, **noised_model_inputs)
                            loss = guidance_fn(
                                x0, t_curr, **(guidance_kwargs or {})
                            )

                            grad = torch.autograd.grad(loss, xt)[0]

                        x0 = x0.detach().requires_grad_(False) 
                        xt = xt.detach().requires_grad_(False) 

                        guidance_adjustment = torch.sqrt(1 - alpha_bar_curr) * grad
                        pred_noise = self._recover_noise(xt, x0, t_curr)
                        pred_noise = pred_noise + guidance_adjustment

                    # --- GENERAL X0 GUIDANCE HOOK ---
                    if guidance_fn is not None and guidance_type == 'x0':
                        x0 = self.forward(xt, t_curr, **noised_model_inputs)

                        with torch.enable_grad():
                            x0 = x0.detach().requires_grad_(True)
                            loss = guidance_fn(
                                x0, t_curr, **(guidance_kwargs or {})
                            )

                            grad = torch.autograd.grad(loss, x0)[0]
                        
                        x0 = x0.detach() - grad.detach()
                        pred_noise = self._recover_noise(xt, x0, t_curr)
                    

                # calculate the cfg reweighted noise
                if cfg_weight > 0:
                    if torch.is_tensor(xt):
                        t_curr, _ = t_curr.chunk(2, dim=0)
                        xt, _ = xt.chunk(2, dim=0)
                        if isinstance(pred_noise, list):
                            assert (
                                len(pred_noise) == 1
                            ), "pred_noise should not be more than 1 element"
                            pred_noise = pred_noise[0]
                    else:
                        t_curr, _ = zip(*[t.chunk(2, dim=0) for t in t_curr])
                        xt, _ = zip(*[x.chunk(2, dim=0) for x in xt])

                    if torch.is_tensor(pred_noise):
                        pred_noise, pred_noise_uncond = pred_noise.chunk(2, dim=0)
                        # cfg on the predicted noise only, then recalculate the x0
                        pred_noise = (
                            1 + cfg_weight
                        ) * pred_noise - cfg_weight * pred_noise_uncond
                    else:
                        pred_noise, pred_noise_uncond = zip(
                            *[pred.chunk(2, dim=0) for pred in pred_noise]
                        )
                        pred_noise = [
                            (1 + cfg_weight) * curr_pred_noise
                            - cfg_weight * curr_pred_noise_uncond
                            for curr_pred_noise, curr_pred_noise_uncond in zip(
                                pred_noise, pred_noise_uncond
                            )
                        ]

                if torch.is_tensor(xt):
                    x0 = self._undiffuse(xt, pred_noise, t_curr)
                else:
                    x0 = [
                        self._undiffuse(curr_xt, curr_pred_noise, t)
                        for curr_xt, curr_pred_noise, t in zip(xt, pred_noise, t_curr)
                    ]

                # sample next step
                if torch.is_tensor(xt):
                    xt = (
                        torch.sqrt(alpha_bar_next) * x0
                        + torch.sqrt(1.0 - alpha_bar_next - sigma**2) * pred_noise
                    )
                    if eta > 0 and i + 1 < steps:
                        xt = xt + sigma * self._get_noise(x0, zero_noise, truncated_noise)
                else:
                    xt = [
                        (
                            torch.sqrt(alpha_bar_next) * curr_x0
                            + torch.sqrt(1.0 - alpha_bar_next - sigma**2)
                            * curr_pred_noise
                        )
                        for curr_pred_noise, curr_x0 in zip(pred_noise, x0)
                    ]
                    if eta > 0 and i + 1 < steps:
                        xt = [
                            curr_xt + sigma * self._get_noise(curr_x0, zero_noise, truncated_noise)
                            for curr_xt, curr_x0 in zip(xt, x0)
                        ]

        return xt

    def _generate_pyramid_scheduling_matrix(
        self, sampling_steps, horizon: int, uncertainty_scale: float = 1.0
    ):
        height = sampling_steps + int((horizon - 1) * uncertainty_scale) + 1
        scheduling_matrix = np.zeros((height, horizon), dtype=np.int64)
        for m in range(height):
            for t in range(horizon):
                scheduling_matrix[m, t] = (
                    sampling_steps + int(t * uncertainty_scale) - m
                )

        return np.clip(scheduling_matrix, 0, sampling_steps)

    @staticmethod
    def _cads_linear_schedule(t: float, tau1: float, tau2: float) -> float:
        """CADS annealing schedule function"""
        if t <= tau1:
            return 1.0
        if t >= tau2:
            return 0.0
        gamma = (tau2 - t) / (tau2 - tau1)
        return gamma

    @staticmethod
    def _cads_add_noise_instance(
        y: torch.Tensor,
        gamma: float,
        noise_scale: float,
        psi: float,
        rescale: bool = True,
    ):
        y_mean, y_std = torch.mean(y), torch.std(y)
        y = np.sqrt(gamma) * y + noise_scale * np.sqrt(1 - gamma) * torch.randn_like(y)
        if rescale:
            y_scaled = (y - torch.mean(y)) / torch.std(y) * y_std + y_mean
            if not torch.isnan(y_scaled).any():
                y = psi * y_scaled + (1 - psi) * y
        return y

    def _cads_add_noise(
        self,
        y: torch.Tensor,
        gamma: float,
        noise_scale: float,
        psi: float,
        rescale: bool = True,
    ) -> torch.Tensor:
        """CADS adding noise to the condition

        Arguments:
        y: Input conditioning
        gamma: Noise level w.r.t t
        noise_scale (float): Noise scale
        psi (float): Rescaling factor
        rescale (bool): Rescale the condition
        """
        if isinstance(y, list):
            y = [
                self._cads_add_noise_instance(yi, gamma, noise_scale, psi, rescale)
                for yi in y
            ]
        else:
            y = self._cads_add_noise_instance(y, gamma, noise_scale, psi, rescale)
        return y

    def _prepare_model_inputs(
        self,
        condition_dict: Dict[str, torch.Tensor],
        curr_step: int = None,
        total_steps: int = None,
        apply_cads: bool = False,
        t1: float = 0.0,
        t2: float = 0.5,
        noise_scale: float = 0.25,
        mixing_factor: float = 0.5,
        rescale: bool = True,
    ):
        """
        Args:
            t1: step to start interpolating full strength
            t2: step to stop affecting the condition
            noise_scale: Scale of noise injected at every time step, default 0.25,
                recommended <= 0.3
            mixing_factor: Regularization factor, lowering this will increase the
                diversity of the images with more chance of divergence, default 1.0
        """
        if apply_cads:
            if self.forcing:
                raise NotImplementedError("not implemented yet")

            t = 1.0 - max(min(curr_step / total_steps, 1.0), 0.0)
            gamma = self._cads_linear_schedule(t, t1, t2)
            noised_condition = {
                k: self._cads_add_noise(v, gamma, noise_scale, mixing_factor, rescale)
                for k, v in condition_dict.items()
            }
            noised_uncondition = {
                k: self._cads_add_noise(
                    (
                        torch.zeros_like(v)
                        if isinstance(v, torch.Tensor)
                        else [torch.zeros_like(item) for item in v]
                    ),
                    gamma,
                    noise_scale,
                    mixing_factor,
                    rescale,
                )
                for k, v in condition_dict.items()
            }
        else:
            noised_condition = {k: v for k, v in condition_dict.items()}
            noised_uncondition = {
                k: (
                    torch.zeros_like(v)
                    if isinstance(v, torch.Tensor)
                    else [torch.zeros_like(item) for item in v]
                )
                for k, v in condition_dict.items()
            }

        noised_model_inputs = {}
        for k in condition_dict.keys():
            if isinstance(noised_condition[k], torch.Tensor):
                noised_model_inputs[k] = torch.cat(
                    [noised_condition[k], noised_uncondition[k]], dim=0
                )
            elif isinstance(noised_condition[k], list):
                noised_model_inputs[k] = [
                    torch.cat([cond, uncond], dim=0)
                    for cond, uncond in zip(noised_condition[k], noised_uncondition[k])
                ]
        return noised_model_inputs