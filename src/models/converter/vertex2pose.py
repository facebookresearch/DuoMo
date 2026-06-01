# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn


def procrustes(x: torch.Tensor, y: torch.Tensor):
    """
    compute transformation (rotation and translation) from x to y
    Args:
        x: B x T x V x 3, where V is the number of vertices and 3 is the vertex
            dimension, B is the batch size, and T is a temporal axis
        y: B x T x V x 3, same as x
    Returns:
        R: B x T x 3 x 3 rotation matrix
        t: B x T x 3 translation vector
        such that Rx+t=y
    """
    # Center the input matrices
    x_centered = x - x.mean(dim=-2, keepdim=True)
    y_centered = y - y.mean(dim=-2, keepdim=True)

    # Compute covariance matrix
    H = torch.matmul(x_centered.transpose(-2, -1), y_centered)

    # Singular Value Decomposition
    U, S, Vt = torch.linalg.svd(H)

    # Compute rotation matrix
    R = torch.matmul(Vt.transpose(-2, -1), U.transpose(-2, -1))

    # Ensure a right-handed coordinate system
    det_R = torch.det(R)
    Vt[..., -1, :] *= det_R.unsqueeze(-1)
    R = torch.matmul(Vt.transpose(-2, -1), U.transpose(-2, -1))

    # Compute translation vector
    t = y.mean(dim=-2) - torch.matmul(R, x.mean(dim=-2)[..., None])[..., 0]
    return R, t


class FeedForwardBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        drop: float=0.1,
    ):
        super().__init__()
        self.mod = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mod(x)


class FeedForward(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 1024,
        layers: int = 4,
    ):
        super().__init__()

        self.mod = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            *[FeedForwardBlock(hidden_dim) for _ in range(layers)],
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: B x T x input_dim
        Returns:
            B x T x output_dim
        """
        return self.mod(x)