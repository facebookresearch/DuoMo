# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os

import torch
from .base_trainer import BaseTrainer
from ..models.backbone.vit import ViT

def get_decoder_cls(cfg):
    if "regressor" in cfg.model.name:
        from ..models.head.regression_head import DecoderPerLandmark as ModelCls
    elif "encdec" in cfg.model.name:
        from ..models.head.regression_head import EncDecPerLandmark as ModelCls

    return ModelCls


class DensLnmkRegressor(BaseTrainer):
    def __init__(self, cfg, viz_dir=None):
        super(DensLnmkRegressor, self).__init__(cfg)

        backbone_cfg = {k: v for k, v in cfg.backbone.items() if not k in ['type', 'name']}
        self.backbone_cfg = backbone_cfg
        self.backbone = ViT(**backbone_cfg).to(self.device)

        decoder_cfg = {k: v for k, v in cfg.model['decoder'].items() if k != 'layer_name'}
        decoder_cls = get_decoder_cls(cfg)
        self.decoder = decoder_cls(**decoder_cfg)

        self.viz_dir = viz_dir
        self.validation_outputs = []
        self.show_results = dict(images=[], preds=[], targets=[])

    def _forward(self, x, cond=None, cond_mask=None):
        features = self.backbone(x)
        pred = self.decoder(features, self.backbone.pos_embed, cond=cond, cond_mask=cond_mask)

        joints2d = pred["joints2d"][..., :2]
        log_sigma2 = pred["joints2d"][..., -1:]
        sigma2 = torch.exp(log_sigma2)
        conf = 1.0 / (2 * sigma2)

        pred["joints2d"] = joints2d
        pred["conf"] = conf
        return pred

    def forward(self, x, cond=None, cond_mask=None):
        features = self.backbone(x)
        pred = self.decoder(features, self.backbone.pos_embed, cond=cond, cond_mask=cond_mask)
        return pred