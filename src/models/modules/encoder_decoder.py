# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional, Tuple

import torch
import torch.nn as nn
from .. import model
from .layers.convolutional_module_layers import (
    DownsamplingConvBlock,
    UpsamplingConvBlock,
    ResidualConvBlock,
)
from .layers.quantizer_module_layers import ResidualVQQuantizer
from ..tools import weights_init
from ...utils.distrib import get_global_rank, is_distributed

"""Code below adapted from VAE chatting codec codebase"""


@model
class ConvEncoderDecoder(nn.Module):
    """Vanilla convolutional VAE"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        latent_dim: int = 1024,
        min_latent_dim: int = 512,
        max_latent_dim: int = 2048,
        strides: Tuple[int] = (1, 2, 2),
        causal: bool = False,
        condition_dim: int = 0,
        residual: bool = False,
    ):
        super().__init__()
        base_channels = max(min_latent_dim, 64)
        max_channels = max_latent_dim
        channels = [
            min(base_channels * 2**i, max_channels) for i in range(len(strides) + 1)
        ]
        self.latent_dim = latent_dim
        self.last_channel = channels[-1]
        if condition_dim > 0:
            input_dim += condition_dim
        self.input_project = nn.Linear(input_dim, base_channels)
        self.input_project.apply(lambda x: weights_init(x))

        # conv encoders
        encoder_instantiator = ResidualConvBlock if residual else DownsamplingConvBlock
        self.enc = nn.ModuleList(
            [
                encoder_instantiator(
                    channels[i], channels[i + 1], stride=strides[i], causal=causal
                )
                for i in range(len(strides))
            ]
        )
        self.enc.apply(lambda x: weights_init(x))

        # linear projection for vae
        self.project_z = nn.Linear(latent_dim + condition_dim, channels[-1])

        # conv decoders
        decoder_instantiator = ResidualConvBlock if residual else UpsamplingConvBlock
        self.dec = nn.ModuleList(
            [
                decoder_instantiator(
                    channels[i + 1], channels[i], stride=strides[i], causal=causal
                )
                for i in range(len(strides) - 1, -1, -1)
            ]
        )
        self.dec.apply(lambda x: weights_init(x))

        # linear projection for output
        self.output_project = nn.Linear(base_channels, output_dim)
        self.output_project.apply(lambda x: weights_init(x))
        self._setup_additional_params()

    def _setup_additional_params(self):
        self.mu = nn.Linear(self.last_channel, self.latent_dim)
        self.logvar = nn.Linear(self.last_channel, self.latent_dim)

    def _compute_latent(self, x):
        mu = self.mu(x)
        logvar = self.logvar(x)
        kl_loss = torch.mean(-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()))
        if self.training:
            z = torch.randn_like(mu) * torch.exp(0.5 * logvar) + mu
        else:
            z = mu
        return z, kl_loss

    def encode(self, x, return_latent_loss: bool = False):
        """
        :param x: B x T x input_dim
        :return: B x T' x latent_dim -> 4x downsample
        """
        x = self.input_project(x)
        for enc_layer in self.enc:
            x = enc_layer(x)
        z, latent_loss = self._compute_latent(x)
        if return_latent_loss:
            return z, latent_loss
        else:
            return z

    def decode(self, x, L: int):
        """
        :param x: B x T' x latent_dim
        :param L: length of the output sequence
        :return: B x T x input_dim
        """
        # decode
        x = self.project_z(x)
        for dec_layer in self.dec:
            x = dec_layer(x)
        x = self.output_project(x)
        if x.shape[1] > L:
            x = x[:, -L:, :].contiguous()
        return x

    def forward(self, x, t):
        """
        Args:
            x: B x T x dim input tensor (note this is conditioning only)
            t: this is just for back compatibility with original code, is ignored here
        """
        L = x.shape[1]
        z, latent_loss = self.encode(x, return_latent_loss=True)
        x = self.decode(z, L=L)
        return x, latent_loss


@model
class ConditionalConvEncoderDecoder(ConvEncoderDecoder):
    """Conditional convolutional VAE"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        latent_dim: int = 1024,
        min_latent_dim: int = 512,
        max_latent_dim: int = 2048,
        strides: Tuple[int, ...] = (1, 2, 2),
        causal: bool = False,
        condition_dim: int = 0,
    ):
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            latent_dim=latent_dim,
            min_latent_dim=min_latent_dim,
            max_latent_dim=max_latent_dim,
            strides=strides,
            causal=causal,
            condition_dim=condition_dim,
        )

    def encode(
        self,
        x,
        return_latent_loss: bool = False,
        reference_body: Optional[torch.Tensor] = None,
    ):
        """
        :param x: B x T x input_dim
        :param y: B x input_dim
        :return: B x T' x latent_dim -> 4x downsample
        """
        # add conditioning signal to the feature dimension
        y = reference_body
        assert y.dim() == 2, f"y should be 2D, got {y.dim()}"
        y_dup = y.unsqueeze(1).repeat(1, x.shape[1], 1)
        x = torch.cat([x, y_dup], dim=-1)

        x = self.input_project(x)
        for enc_layer in self.enc:
            x = enc_layer(x)
        z, latent_loss = self._compute_latent(x)
        if return_latent_loss:
            return z, latent_loss
        else:
            return z

    def decode(self, x, L: int, reference_body: Optional[torch.Tensor] = None):
        """
        :param x: B x T' x latent_dim
        :param y: B x input_dim
        :param L: length of the output sequence
        :return: B x T x input_dim
        """
        y = reference_body
        assert y.dim() == 2, f"y should be 2D, got {y.dim()}"
        y_dup = y.unsqueeze(1).repeat(1, x.shape[1], 1)
        x = torch.cat([x, y_dup], dim=-1)

        # decode
        x = self.project_z(x)
        for dec_layer in self.dec:
            x = dec_layer(x)
        x = self.output_project(x)
        if x.shape[1] > L:
            x = x[:, -L:, :].contiguous()
        return x

    def forward(self, x, t, **additional_inputs):
        """
        Args:
            x: B x T x dim input tensor (note this is conditioning only)
            t: this is just for back compatibility with original code, is ignored here
        """
        L = x.shape[1]
        z, latent_loss = self.encode(x, return_latent_loss=True, **additional_inputs)
        x = self.decode(z, L=L, **additional_inputs)
        return x, latent_loss


@model
class ConvEncoderDecoderQuantized(ConvEncoderDecoder):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        latent_dim: int = 1024,
        min_latent_dim: int = 512,
        max_latent_dim: int = 2048,
        strides: Tuple[int] = (1, 2, 2),
        n_tokens: int = 1024,
        n_quantizers: int = 4,
        contrastive_loss: bool = False,
    ):
        self.n_tokens = n_tokens
        self.latent_dim = latent_dim
        self.n_quantizers = n_quantizers
        self.contrastive_loss = contrastive_loss
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            latent_dim=latent_dim,
            min_latent_dim=min_latent_dim,
            max_latent_dim=max_latent_dim,
            strides=strides,
        )

    def _setup_additional_params(self):
        self.quantizer = ResidualVQQuantizer(
            n_tokens=self.n_tokens,
            latent_dim=self.latent_dim,
            n_quantizers=self.n_quantizers,
        )

    def _compute_latent(self, x):
        if is_distributed():
            print(f"{get_global_rank()}: before")
        out = self.quantizer(x)
        x, latent_loss = out["recon"], out["vq_loss"]
        if is_distributed():
            print(f"{get_global_rank()}: after")
        return x, latent_loss