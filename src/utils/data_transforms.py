# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from typing import Dict, List

import numpy as np

import torch
from .enums import FeatName


class FeatureHandler:
    """Generic class that handles concat and split inputs/outputs to the network"""

    def __init__(
        self,
        operating_features: List[str],
        warn_on_gather: bool = True,
    ):
        super().__init__()
        self.operating_features = operating_features
        self.splits = []
        self.warn = warn_on_gather
        self.dynamic_version = None

    @staticmethod
    def _check_dimension(tensors: List[torch.Tensor], dim: int):
        return all(tensor.shape[dim] == tensors[0].shape[dim] for tensor in tensors)

    def _check_version(self, tensors: List[torch.Tensor]):
        self.dynamic_version = "concat"
        if len(tensors) <= 1:
            return

        for i in range(tensors[0].dim() - 1):
            if not self._check_dimension(tensors, i):
                self.dynamic_version = "append"
                break

        # if self.warn:
        #     warnings.warn(
        #         f"{self.__class__.__name__}.gather: using {self.dynamic_version}"
        #     )
        #     self.warn = False

    def gather(
        self, data: Dict[str, torch.Tensor]
    ) -> torch.Tensor | List[torch.Tensor]:
        feat_list = [data[feat] for feat in self.operating_features]
        if self.dynamic_version is None:
            self._check_version(feat_list)

        if self.dynamic_version == "concat":
            self.splits = [feat.shape[-1] for feat in feat_list]
            x0 = torch.cat(feat_list, dim=-1)
        else:
            x0 = feat_list

        return x0

    def split(self, data: torch.Tensor | List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.dynamic_version == "concat":
            ends = np.cumsum(self.splits)
            starts = [0] + ends[:-1].tolist()
            data_dict = {}
            for op_feat, start, end in zip(self.operating_features, starts, ends):
                data_dict[op_feat] = data[..., start:end]
        else:
            data_dict = {}
            for i, op_feat in enumerate(self.operating_features):
                data_dict[op_feat] = data[i]
        return data_dict