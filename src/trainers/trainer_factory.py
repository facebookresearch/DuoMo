# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from logging import Logger

import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from .base_trainer import Trainer
from ..utils.config import instantiate_from_name


def create_trainer(
    cfg: OmegaConf,
    model: nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    preprocessor: nn.Module,
    logger: Logger,
) -> Trainer:
    trainer_instance = instantiate_from_name(
        cfg.trainer.module_name,
        **{
            "model": model,
            "train_dl": train_dl,
            "val_dl": val_dl,
            "preprocessor": preprocessor,
            "cfg": cfg,
            "logger": logger,
        },
    )
    logger.info(f"[trainer_factory.py] trainer: {trainer_instance.__class__.__name__}")
    return trainer_instance