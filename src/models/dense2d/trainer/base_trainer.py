# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import wandb
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger

# from llib.datasets.training.BEDLAM import BEDLAMDataset
# from llib.datasets.validation.EMDB import EMDBDataset

class BaseTrainer(pl.LightningModule):
    def __init__(self, cfg):
        super(BaseTrainer, self).__init__()

        # Default settings
        self.cfg = cfg
        self.backbone = None
        self.decoder = None
        self.integrator = None