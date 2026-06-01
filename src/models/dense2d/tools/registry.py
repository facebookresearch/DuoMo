# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import glob
import torch


def load_model(cfg, device):
    if "regressor" in cfg.model.name or "encdec" in cfg.model.name:
        from ..trainer.regressor import DensLnmkRegressor as ModelCls    
    return ModelCls(cfg).to(device)


def load_checkpoint(model, ckpt_dir):
    checkpoint_pth_list = sorted(glob.glob(os.path.join(ckpt_dir, "*.ckpt")))
    checkpoint_pth = checkpoint_pth_list[-1]    # The most recent one
    state_dict = torch.load(checkpoint_pth, weights_only=False)['state_dict']
    model.load_state_dict(state_dict, strict=False)
    return model