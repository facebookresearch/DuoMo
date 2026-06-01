# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from abc import abstractmethod

import torch.nn as nn


class BaseProcess(nn.Module):
    @abstractmethod
    def prepare_inputs(self, **kwargs):
        """Prepare the inputs for the model, including the conditioning.
            (e.g. noise, timesteps, etc)
        Args:
            depends on the model, but usually includes:
                - gt: ground truth data in concatenated format (body, hands, face, etc)
                - data: dictionary of remaining data including conditioning (audio, etc)
        """
        raise NotImplementedError("prepare_inputs is not implemented")