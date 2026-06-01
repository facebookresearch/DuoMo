# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch.nn as nn


def weights_init(m: nn.Module):
    """function to do the weight initialization for the model"""
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv1d):
        nn.init.xavier_uniform_(m.weight)
        try:
            nn.init.constant_(m.bias, 0.01)
        except Exception as e:
            print(f"failed to initialize bias with error {e}")
            pass