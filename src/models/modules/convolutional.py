# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from .layers.convolutional_module_layers import ConvNormRelu


# Code below adapted from TalkSHOW codebase: vanilla convolution
class ConvDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        identity=True,
    ):
        super().__init__()
        self.identity = identity
        norm = "ln"

        self.decoder = nn.ModuleList()
        self.final_out = nn.ModuleList()

        self.decoder.append(
            nn.Sequential(
                ConvNormRelu(input_dim, 64, norm=norm),
                ConvNormRelu(64, 64, norm=norm),
                ConvNormRelu(64, 64, norm=norm),
            )
        )
        self.final_out.append(nn.Conv1d(64, output_dim, 1, 1))

    def forward(self, x, t):
        """
        Args:
            x: B x T x dim input tensor (note this is conditioning only)
            t: this is just for back compatibility with the original code, ignored here
        """
        out = []
        x = x.transpose(1, 2)
        for i in range(self.decoder.__len__()):
            mid = self.decoder[i](x)
            mid = self.final_out[i](mid)
            out.append(mid)
        out = torch.cat(out, dim=1)
        out = out.transpose(1, 2)
        return out