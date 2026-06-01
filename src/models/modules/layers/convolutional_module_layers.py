# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
import torch.nn as nn

"""Code below adapted from VAE chatting codec codebase"""


# ** GENERAL convolutional layers **


def get_odd_kernel_size_from_stride(stride: int) -> int:
    """
    to make padding easier for vanilla convolutions, return only odd kernel sizes
    because only symmetric padding is supported with *DConvs
    """
    kernel_size = 2 * stride
    if kernel_size % 2 == 0:
        kernel_size += 1
    return kernel_size


class CausalConv1d(nn.Module):
    """1D causal convloution w/ 1-side padding."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        dilation=1,
        groups=1,
        bias=True,
        pad_buffer=None,
    ):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        self.pad_length = (kernel_size - 1) * dilation
        if pad_buffer is None:
            pad_buffer = torch.zeros(1, in_channels, self.pad_length)
        self.register_buffer("pad_buffer", pad_buffer)

    def forward(self, x):
        """
        :param x: B x in_channels x T
        :return: B x out_channels x T'
        """
        x = nn.functional.pad(x, pad=(self.pad_length, 0))
        x = self.conv(x)
        return x

    def inference(self, x):
        x = torch.cat((self.pad_buffer, x), -1)
        self.pad_buffer = x[:, :, -self.pad_length :]
        x = self.conv(x)
        return x

    def reset_buffer(self):
        self.pad_buffer.zero_()


class CausalConvTranspose1d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        groups=1,
        bias=True,
        pad_buffer=None,
    ):
        super().__init__()
        self.stride = stride

        self.deconv = nn.ConvTranspose1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            output_padding=0,
            groups=groups,
            bias=bias,
        )

        self.pad_length = math.ceil(kernel_size / stride) - 1
        if pad_buffer is None:
            pad_buffer = torch.zeros(1, in_channels, self.pad_length)
        self.register_buffer("pad_buffer", pad_buffer)

    def forward(self, x):
        x = nn.functional.pad(x, pad=(self.pad_length, 0), mode="replicate")
        x = self.deconv(x)[:, :, self.stride : -self.stride]
        return x

    def inference(self, x):
        x = torch.cat((self.pad_buffer, x), -1)
        self.pad_buffer = x[:, :, -self.pad_length :]
        x = self.deconv(x)[:, :, self.stride : -self.stride]
        return x

    def reset_buffer(self):
        self.pad_buffer.zero_()


class ProjConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ):
        super().__init__()
        self.stride = 1

        self.residual_block = nn.Sequential(
            nn.GELU(),
            CausalConv1d(in_channels, in_channels, kernel_size=5),
            nn.GELU(),
            CausalConv1d(in_channels, in_channels, kernel_size=3),
            nn.GELU(),
            CausalConv1d(in_channels, in_channels, kernel_size=1),
        )
        self.proj = CausalConv1d(in_channels, out_channels, kernel_size=2)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x):
        """
        :param x: B x T x in_channels
        :param return: B x T//stride x out_channels
        """
        x = x.permute(0, 2, 1).contiguous()
        x = x + self.residual_block(x)
        if x.shape[-1] % self.stride > 0:
            pad = x.shape[-1] - x.shape[-1] % self.stride
            x = nn.functional.pad(x, pad=(pad, 0))
        x = self.proj(x)
        x = x.permute(0, 2, 1).contiguous()
        x = self.norm(x)
        return x


# ** VAE/UNET specific convolutional layers **
class ResidualConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        causal: bool = False,
    ):
        super().__init__()
        self.stride = stride
        self.causal = causal

        instantiator = CausalConv1d if causal else nn.Conv1d
        kernel_size = 2 * stride if causal else get_odd_kernel_size_from_stride(stride)
        padding = math.floor((kernel_size - stride) / 2)
        kwargs = {} if causal else {"padding": padding, "padding_mode": "replicate"}

        self.norm = nn.LayerNorm(in_channels)
        self.conv_gelu = nn.Sequential(
            instantiator(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                **kwargs
            ),
            nn.GELU(),
        )
        self.linear = nn.Linear(out_channels, out_channels)

    def forward(self, x):
        """
        :param x: B x T x in_channels
        :param return: B x T//stride x out_channels
        """
        x_skip = self.norm(x)
        x_skip = x_skip.permute(0, 2, 1).contiguous()

        x_skip = self.conv_gelu(x_skip)
        if (x_skip.shape[-1] % self.stride > 0) and self.causal:
            pad = x_skip.shape[-1] - x_skip.shape[-1] % self.stride
            x_skip = nn.functional.pad(x_skip, pad=(pad, 0))

        x_skip = x_skip.permute(0, 2, 1).contiguous()
        x_skip = self.linear(x_skip)

        if x_skip.shape != x.shape:
            # NOTE: not truly a residual connection because you are not adding
            return x_skip

        x_residual = x + x_skip
        return x_residual


class DownsamplingConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        causal: bool = False,
    ):
        super().__init__()
        self.stride = stride
        self.causal = causal

        instantiator = CausalConv1d if causal else nn.Conv1d
        kwargs = {} if causal else {"padding": 1, "padding_mode": "replicate"}
        self.residual_block = nn.Sequential(
            nn.GELU(),
            instantiator(in_channels, in_channels, kernel_size=3, **kwargs),
            nn.GELU(),
            instantiator(in_channels, in_channels, kernel_size=1),
        )

        kernel_size = 2 * stride if causal else get_odd_kernel_size_from_stride(stride)
        padding = math.floor((kernel_size - stride) / 2)
        kwargs = {} if causal else {"padding": padding, "padding_mode": "replicate"}
        self.down = instantiator(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, **kwargs
        )

        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x):
        """
        :param x: B x T x in_channels
        :param return: B x T//stride x out_channels
        """
        x = x.permute(0, 2, 1).contiguous()

        x = x + self.residual_block(x)
        if (x.shape[-1] % self.stride > 0) and self.causal:
            pad = x.shape[-1] - x.shape[-1] % self.stride
            x = nn.functional.pad(x, pad=(pad, 0))

        x = self.down(x)
        x = x.permute(0, 2, 1).contiguous()

        x = self.norm(x)

        return x


class UpsamplingConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        causal: bool = False,
    ):
        super().__init__()
        self.stride = stride
        self.causal = causal

        up_instantiator = CausalConvTranspose1d if causal else nn.ConvTranspose1d
        kernel_size = 2 * stride if causal else get_odd_kernel_size_from_stride(stride)
        padding = math.floor((kernel_size - stride) / 2)
        kwargs = (
            {}
            if causal
            else {"padding": padding, "output_padding": 1 if stride > 1 else 0}
        )
        self.up = up_instantiator(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, **kwargs
        )

        instantiator = CausalConv1d if causal else nn.Conv1d
        kwargs = {} if causal else {"padding": 1, "padding_mode": "replicate"}
        self.residual_block = nn.Sequential(
            nn.GELU(),
            instantiator(out_channels, out_channels, kernel_size=3, **kwargs),
            nn.GELU(),
            instantiator(out_channels, out_channels, kernel_size=1),
        )
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x, length=None):
        """
        :param x: B x T x in_channels
        :param length: desired output length; return full length if None
        :param return: B x T*stride x out_channels
        """
        x = x.permute(0, 2, 1).contiguous()

        x = self.up(x)
        if (length is not None and length < x.shape[-1]) and self.causal:
            x = x[..., -length:]

        x = x + self.residual_block(x)
        x = x.permute(0, 2, 1).contiguous()

        x = self.norm(x)

        return x


# ** THIRD PARTY implementations for baseline comparison **


class ConvNormRelu(nn.Module):
    """
    TALKSHOW implementation of conv-bn-relu
    (B,C_in,H,W) -> (B, C_out, H, W)
    there exist some kernel size that makes the result is not H/s
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        type="1d",
        leaky=False,
        downsample=False,
        kernel_size=None,
        stride=None,
        padding=None,
        p=0,
        groups=1,
        residual=False,
        norm="bn",
    ):
        """
        conv-bn-relu
        """
        super(ConvNormRelu, self).__init__()
        self.residual = residual
        self.norm_type = norm
        # kernel_size = k
        # stride = s

        if kernel_size is None and stride is None:
            if not downsample:
                kernel_size = 3
                stride = 1
            else:
                kernel_size = 4
                stride = 2

        if padding is None:
            if isinstance(kernel_size, int) and isinstance(stride, tuple):
                padding = tuple(int((kernel_size - st) / 2) for st in stride)
            elif isinstance(kernel_size, tuple) and isinstance(stride, int):
                padding = tuple(int((ks - stride) / 2) for ks in kernel_size)
            elif isinstance(kernel_size, tuple) and isinstance(stride, tuple):
                padding = tuple(
                    int((ks - st) / 2) for ks, st in zip(kernel_size, stride)
                )
            else:
                padding = int((kernel_size - stride) / 2)

        if self.residual:
            if downsample:
                if type == "1d":
                    self.residual_layer = nn.Sequential(
                        nn.Conv1d(
                            in_channels=in_channels,
                            out_channels=out_channels,
                            kernel_size=kernel_size,
                            stride=stride,
                            padding=padding,
                        )
                    )
                elif type == "2d":
                    self.residual_layer = nn.Sequential(
                        nn.Conv2d(
                            in_channels=in_channels,
                            out_channels=out_channels,
                            kernel_size=kernel_size,
                            stride=stride,
                            padding=padding,
                        )
                    )
            else:
                if in_channels == out_channels:
                    self.residual_layer = nn.Identity()
                else:
                    if type == "1d":
                        self.residual_layer = nn.Sequential(
                            nn.Conv1d(
                                in_channels=in_channels,
                                out_channels=out_channels,
                                kernel_size=kernel_size,
                                stride=stride,
                                padding=padding,
                            )
                        )
                    elif type == "2d":
                        self.residual_layer = nn.Sequential(
                            nn.Conv2d(
                                in_channels=in_channels,
                                out_channels=out_channels,
                                kernel_size=kernel_size,
                                stride=stride,
                                padding=padding,
                            )
                        )

        in_channels = in_channels * groups
        out_channels = out_channels * groups
        if type == "1d":
            self.conv = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
            )
            self.norm = nn.BatchNorm1d(out_channels)
            self.dropout = nn.Dropout(p=p)
        elif type == "2d":
            self.conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
            )
            self.norm = nn.BatchNorm2d(out_channels)
            self.dropout = nn.Dropout2d(p=p)
        if norm == "gn":
            self.norm = nn.GroupNorm(2, out_channels)
        elif norm == "ln":
            self.norm = nn.LayerNorm(out_channels)
        if leaky:
            self.relu = nn.LeakyReLU(negative_slope=0.2)
        else:
            self.relu = nn.ReLU()

    def forward(self, x, **kwargs):
        if self.norm_type == "ln":
            out = self.dropout(self.conv(x))
            out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        else:
            out = self.norm(self.dropout(self.conv(x)))
        if self.residual:
            residual = self.residual_layer(x)
            out += residual
        return self.relu(out)