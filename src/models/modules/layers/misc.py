# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
import torch.nn as nn


class Permute(nn.Module):
    def __init__(
        self, *args
    ):  # should be the arguments for torch.permute, e.g.: 0, 2, 1
        super().__init__()
        self.permutation = args  # permutation

    def forward(self, x):
        return x.permute(self.permutation).contiguous()


class Skip(nn.Module):
    def __init__(
        self,
        inner_module: nn.Module,
        input_size: int = None,
        output_size: int = None,
    ):
        super().__init__()
        self.inner = inner_module
        if input_size is not None and output_size is not None:
            self.skip = nn.Linear(input_size, output_size)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        """
        :param x: ... x input_size tensor
        :return: ... x output_size tensor, assume output_size == input_size
            if none is specified
        """
        return self.skip(x) + self.inner(x)


class FiLM(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.film = nn.Sequential(nn.Mish(), nn.Linear(dim, dim * 2))

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        """
        :param x: B x T x dim tensor
        :param cond: B x dim tensor or B x T x dim tensor
        :return: B x T x dim tensor as scale(cond) * x + bias(cond)
        """
        cond = self.film(cond)
        scale, bias = torch.chunk(cond, chunks=2, dim=-1)
        if len(cond.shape) == 2:
            scale = scale.view(scale.shape[0], 1, scale.shape[-1])
            bias = bias.view(bias.shape[0], 1, bias.shape[-1])
        x = (scale + 1) * x + bias
        return x


class FeedForwardBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = None,
        dropout: float = 0.0,
        skip: bool = True,
        dim: int = -1,
    ):
        super().__init__()
        self.skip = skip
        self.dim = dim

        if hidden_size is None:
            hidden_size = input_size * 4

        self.feedforward = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, input_size),
        )

    def forward(self, x):
        """
        :param x: input tensor where size[dim] == input_size
        :return: output tensor where size[dim] == input_size
        """
        x = x.transpose(-1, self.dim).contiguous()
        if self.skip:
            x = self.feedforward(x) + x
        else:
            x = self.feedforward(x)
        x = x.transpose(-1, self.dim).contiguous()
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 1024):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor):
        """
        :param x: B x T x dim
        :return: B x T x dim
        """
        assert x.shape[1] <= self.pe.shape[0]
        x = x + self.pe[None, : x.shape[1], :]
        return x


class AdaLnZero(nn.Module):
    def __init__(
        self,
        dim: int,
    ):
        super().__init__()
        self.dim = dim
        self.linear = nn.Linear(dim, 3 * dim)
        self.linear.weight.data[0:dim, :] = 0
        self.linear.bias.data.zero_()

    def forward(self, x):
        """
        :param x: ... x dim
        :return: alpha, beta, gamma of shape ... x dim
        """
        x = self.linear(x)
        alpha, beta, gamma = x.split(self.dim, dim=-1)
        return alpha, beta, gamma