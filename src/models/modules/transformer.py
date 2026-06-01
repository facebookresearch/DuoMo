# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Optional, Tuple

import numpy as np

import torch
import torch.nn as nn
from .. import model
from .layers.transformer_module_layers import (
    MMDiWindowedTransformerBlock,
    TimeEmbedding,
    WindowedTransformerBlock,
)

from .layers.convolutional_module_layers import (
    DownsamplingConvBlock,
    ProjConvBlock,
    UpsamplingConvBlock,
)

from ..tools import weights_init
from omegaconf import OmegaConf
from .layers.misc import AdaLnZero
from timm.models.vision_transformer import Mlp


class BaseTransformer(nn.Module):
    """Base transformer with funcitons for optional output layers and conv layers"""

    def _set_optional_output_layers(
        self,
        output_per_layer: Optional[List] = None,
        d_model: int = 512,
        output_dim: int = 256,
    ):
        """Add a linear layer per part based output"""
        if output_per_layer is not None:
            self.apply_output_layers = True
            self.output_blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        # bottleneck layer
                        nn.Linear(sub_output_dim, max(2, int(sub_output_dim / 2))),
                        nn.GELU(),
                        nn.Linear(max(2, int(sub_output_dim / 2)), sub_output_dim),
                    )
                    for sub_output_dim in output_per_layer
                ]
            )
            self.sub_output_dim = np.cumsum(output_per_layer)
            self.sub_output_dim = np.insert(self.sub_output_dim, 0, 0)
        else:
            self.apply_output_layers = False
            self.out = nn.Linear(d_model, output_dim)

    def _set_optional_conv_layers(
        self,
        output_conv_layer: bool = False,
        channels: List[int] | int = 256,
        strides: Tuple[int] = (1, 2, 2),
        version: int = 3,  # debugging, eventually just pick one
        causal: bool = False,
    ):
        """Add convolutional layers at the end of the transformer"""
        if output_conv_layer:
            self.apply_conv_layers = True
            if version == 4:
                # upsampling
                rev_channels = channels[::-1]
                rev_strides = strides[::-1]
                upsample_layers = [
                    UpsamplingConvBlock(
                        rev_channels[i],
                        rev_channels[i + 1],
                        stride=rev_strides[i],
                        causal=causal,
                    )
                    for i in range(len(rev_strides))
                ]
                self.conv_layers = nn.Sequential(*upsample_layers)
                self.conv_layers.apply(lambda x: weights_init(x))
            elif version == 3:
                # encoder
                enc = [
                    DownsamplingConvBlock(
                        channels, channels, stride=strides[i], causal=causal
                    )
                    for i in range(len(strides))
                ]
                enc = nn.Sequential(*enc)
                enc.apply(lambda x: weights_init(x))
                # decoder
                dec = [
                    UpsamplingConvBlock(
                        channels, channels, stride=strides[i], causal=causal
                    )
                    for i in range(len(strides) - 1, -1, -1)
                ]
                dec = nn.Sequential(*dec)
                dec.apply(lambda x: weights_init(x))
                self.conv_layers = nn.Sequential(enc, dec)
            elif version == 2:
                self.conv_layers = nn.Sequential(
                    DownsamplingConvBlock(channels, channels, stride=2, causal=causal),
                    UpsamplingConvBlock(channels, channels, stride=2, causal=causal),
                )
            else:
                self.conv_layers = ProjConvBlock(channels, channels)
        else:
            self.apply_conv_layers = False

    def _apply_optional_output_layers(self, x: torch.Tensor) -> torch.Tensor:
        """
        apply output layers where each sub output gets their own linear layer
        and then concatenated together
        """
        if self.apply_output_layers:
            return torch.cat(
                [
                    self.output_blocks[i](
                        x[
                            ...,
                            self.sub_output_dim[i] : self.sub_output_dim[i + 1],
                        ]
                    )
                    for i in range(len(self.output_blocks))
                ],
                dim=-1,
            )
        else:
            x = self.out(x)
        return x

    def _apply_optional_conv_layers(self, x: torch.Tensor, L: int) -> torch.Tensor:
        """apply convolutional layers as extra post processing"""
        if self.apply_conv_layers:
            x = self.conv_layers(x)
            if x.shape[1] > L:
                x = x[:, -L:, :].contiguous()
            return x
        return x


@model
class WindowedTransformer(BaseTransformer):
    def __init__(
        self,
        input_dim: int = 256,
        output_dim: int = 256,
        window_per_layer: Tuple[Tuple[int]] = (
            (20, 0),
            (20, 0),
            (20, 0),
            (20, 0),
        ),
        d_model: int = 512,
        hidden_dim: int = 1024,
        heads: int = 4,
        dropout: float = 0.0,
        output_per_layer: Optional[List] = None,
        output_conv_layer: bool = False,
        output_mlp_layer: bool = False,
        fft_attn: bool = False,
        strides: Tuple[int] = (1, 2, 2),
        operating_features_kwargs: Optional[List[dict]] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.time_embed = TimeEmbedding(d_model)
        self.input_proj = nn.Linear(input_dim, d_model)

        # set up the transformer layers
        self.transformer_blocks = nn.ModuleList(
            [
                WindowedTransformerBlock(
                    d_model,
                    hidden_dim=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                    window_left=window_left,
                    window_right=window_right,
                    fft_attn=fft_attn,
                )
                for (window_left, window_right) in window_per_layer
            ]
        )
        self.transformer_blocks.apply(lambda x: weights_init(x))

        # set optional final layers before projection
        self._set_optional_output_layers(
            output_per_layer=output_per_layer,
            d_model=d_model,
            output_dim=output_dim,
        )

    def forward(self, x, t, body_height=None):
        """
        :param x: B x T x input_dim noisy samples concat with conditioning if exists
        :param t: B-dimensional time step tensor in [0, 1]
        :return: B x T x output_dim denoised samples
        """
        T = x.shape[1]
        t = self.time_embed(t)

        if body_height is not None:
            t = t + body_height

        x = self.input_proj(x)
        for block in self.transformer_blocks:
            x = block(x, t)

        x = self._apply_optional_output_layers(x)
        return x

    def _set_optional_output_layers(
        self,
        output_per_layer: Optional[List] = None,
        d_model: int = 512,
        output_dim: int = 256,
    ):
        """Add a linear layer per part based output"""
        if output_per_layer is not None:
            self.apply_output_layers = True
            self.output_blocks = nn.ModuleList(
                [
                    nn.Linear(d_model, sub_output_dim) 
                    for sub_output_dim in output_per_layer
                ]
            )
            self.output_blocks.apply(lambda x: weights_init(x))

        else:
            self.apply_output_layers = False
            self.out = nn.Linear(d_model, output_dim)
            self.out.apply(lambda x: weights_init(x))

    def _apply_optional_output_layers(self, x: torch.Tensor) -> torch.Tensor:
        """
        apply output layers where each sub output gets their own linear layer
        and then concatenated together
        """
        if self.apply_output_layers:
            x = torch.cat(
                [block(x) for block in self.output_blocks], 
                dim = -1,
            )
        else:
            x = self.out(x)

        return x


@model
class MMWindowedTransformer(BaseTransformer):
    ''' A simple version of MMDiT, w/out separate weights'''
    def __init__(
        self,
        input_dims: List[int],
        output_dim: int,
        window_per_layer: Tuple[Tuple[int]] = (
            (20, 0),
            (20, 0),
            (20, 0),
            (20, 0),
        ),
        d_model: int = 512,
        hidden_dim: int = 1024,
        heads: int = 4,
        dropout: float = 0.0,
        output_per_layer: Optional[List] = None,
        output_conv_layer: bool = False,
        fft_attn: bool = False,
        strides: Tuple[int] = (1, 2, 2),
        **kwargs
    ):
        super().__init__()
        self.time_embed = TimeEmbedding(d_model)

        # create projection layers to d_model
        self.input_projs = nn.ModuleList(
            [
                nn.Linear(input_dim, d_model) for input_dim in input_dims
            ]
        )

        # set up the transformer layers
        self.transformer_blocks = nn.ModuleList(
            [
                WindowedTransformerBlock(
                    d_model,
                    hidden_dim=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                    window_left=window_left,
                    window_right=window_right,
                    fft_attn=fft_attn,
                    mm_rope=len(input_dims),
                )
                for (window_left, window_right) in window_per_layer
            ]
        )
        self.transformer_blocks.apply(lambda x: weights_init(x))


        # set optional final layers before projection
        self._set_optional_conv_layers(
            output_conv_layer=output_conv_layer,
            channels=d_model,
        )
        self._set_optional_output_layers(
            output_per_layer=output_per_layer,
            d_model=d_model,
            output_dim=output_dim,
        )

    def forward(
        self,
        xs: List[torch.Tensor],
        t: torch.Tensor,
    ):
        """
        :param xs: List[B x T x feat_dim] x m, where m is number of modalities,
            e.g. noise, audio, text
        :param t: B-dimensional time step tensor in [0, 1]
        :return: B x T x output_dim denoised samples
        """
        T = xs[-1].shape[1]
        t = self.time_embed(t)

        # project and encode via transformer
        xs = [input_proj(x) for x, input_proj in zip(xs, self.input_projs)]
        xs = torch.cat(xs, dim=1) # concat on sequence 
        for block in self.transformer_blocks:
            xs = block(xs, t)

        # operating only on noise modality
        xs_out = torch.split(xs, T, dim=1)[-1]
        xs_out = self._apply_optional_conv_layers(xs_out, L=T)
        xs_out = self._apply_optional_output_layers(xs_out)

        return xs_out


@model
class MMDiWindowedTransformer(BaseTransformer):
    def __init__(
        self,
        input_dims: List[int],
        output_dim: int,
        window_per_layer: Tuple[Tuple[int]] = (
            (20, 0),
            (20, 0),
            (20, 0),
            (20, 0),
        ),
        d_models: List[int] = [256],
        hidden_dim: int = 1024,
        heads: int = 4,
        dropout: float = 0.0,
        output_per_layer: Optional[List] = None,
        output_conv_layer: bool = False,
        fft_attn: bool = False,
        strides: Tuple[int] = (1, 2, 2),
        **kwargs
    ):
        super().__init__()
        assert len(input_dims) == len(d_models), "need to specify dims appropriately"
        self.time_embed = TimeEmbedding(d_models[0])

        # create projection layers to d_model
        self.input_projs = nn.ModuleList(
            [
                nn.Linear(input_dim, d_model)
                for input_dim, d_model in zip(input_dims, d_models)
            ]
        )
        self.transformer_blocks = nn.ModuleList(
            [
                MMDiWindowedTransformerBlock(
                    d_models,
                    hidden_dim=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                    window_left=window_left,
                    window_right=window_right,
                    fft_attn=fft_attn,
                )
                for (window_left, window_right) in window_per_layer
            ]
        )
        self.transformer_blocks.apply(lambda x: weights_init(x))

        # set optional final layers before projection
        self._set_optional_conv_layers(
            output_conv_layer=output_conv_layer,
            channels=d_models[-1],
        )
        self._set_optional_output_layers(
            output_per_layer=output_per_layer,
            d_model=d_models[-1],
            output_dim=output_dim,
        )

    def forward(
        self,
        xs: List[torch.Tensor],
        t: torch.Tensor,
        reference_body: Optional[torch.Tensor] = None,
    ):
        """
        :param xs: List[B x T x feat_dim] x m, where m is number of modalities,
            e.g. noise, audio, text
        :param t: B-dimensional time step tensor in [0, 1]
        :return: B x T x output_dim denoised samples
        """
        T = xs[-1].shape[1]
        t = self.time_embed(t)

        if reference_body is not None:
            t = t + reference_body  # add reference_body to time embedding

        # project and encode via transformer
        xs = [input_proj(x) for x, input_proj in zip(xs, self.input_projs)]
        for block in self.transformer_blocks:
            xs = block(xs, t)

        # operating only on noise modality
        xs_out = xs[-1]
        xs_out = self._apply_optional_conv_layers(xs_out, L=T)
        xs_out = self._apply_optional_output_layers(xs_out)
        # return [xs[:-1], xs_out]  # need to return the remainder for 0 loss
        return xs_out