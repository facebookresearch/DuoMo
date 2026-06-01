# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
from logging import Logger

import torch.nn as nn
from omegaconf import OmegaConf
from .modules import input_wrapper as input_wrappers
from . import ModelRegistry, ProcessRegistry


def instantiate_condition(
    condition_cfg: OmegaConf, model_backbone: nn.Module, logger: Logger
):
    """helper method to instantiate the specific wrappers for each conditioning
    condition_cfg should be the config specifying which conditioning to use
    """
    if len(condition_cfg) > 0:
        version = condition_cfg.get("version", "naive")
        assert (
            version == "mmdi" or version == "naive" or version == "fusion"
        ), f"{version} for input wrapper not supported"

        model_wcond = input_wrappers.CondAggregateWrapper(
            model_backbone,
            logger,
            time_aligned_conditioning_cfgs=condition_cfg.get(
                "time_aligned_conditioning", {}
            ),
            static_conditioning_cfgs=condition_cfg.get("static_conditioning", {}),
            version=version,
        )
    else:
        model_wcond = input_wrappers.NoCondWrapper(model_backbone)
    return model_wcond


def instantiate_model_backbone_from_registry(
    model_name: str, cfg: OmegaConf, logger: Logger
) -> nn.Module:
    """helper method to instantiate model from registry"""

    # Keep model name compatible with previous instantiation method
    model_name = ".".join(model_name.split(".")[-2:])

    logger.info("Instantiating model backbone from registry")
    model = ModelRegistry().get_model_cls(model_name)(**cfg.model.backbone.kwargs)
    return model


def instantiate_process_from_registry(
    process_name: str, model: nn.Module, cfg: OmegaConf, logger: Logger
) -> nn.Module:
    """helper method to instantiate process from registry"""

    # Keep process name compatible with previous instantiation method
    process_name = ".".join(process_name.split(".")[-2:])

    logger.info("Instantiating process  from registry")
    process = ProcessRegistry().get_process_cls(process_name)(
        model=model, **cfg.model.process.kwargs
    )
    return process


def create_model(cfg: OmegaConf, logger: Logger = None) -> nn.Module:
    """
    helper method to instantiate model depending on name
    The current structure of the model involves the following:
    1. the backbone architecture. ideally this is disentangled from the input/specific
        training paradigm, etc.
    2. the input wrapper. this will make sure the conditioning is correctly
        formatted/inputted into the model.
    3. the model process. contains specific functions for each paradigm.
        e.g., for diffusion it will have ddpm/ddim/noise functions, etc.
    """
    if logger is None:
        logger = get_dummy_logger()

    backbone_name = cfg.model.backbone_module_name
    # --> step 1: create the backbone architecture
    # model_backbone = instantiate_from_name(backbone_name, **cfg.model.backbone.kwargs)
    model_backbone = instantiate_model_backbone_from_registry(
        backbone_name, cfg, logger
    )
    logger.info(f"[model_factory.py] backbone: {model_backbone.__class__.__name__}")

    # --> step 2: create the input wrapper
    model_wcond = instantiate_condition(
        cfg.model.get("conditions", {}), model_backbone, logger
    )
    logger.info(f"[model_factory.py] wrapper: {model_wcond.__class__.__name__}")

    # --> step 3: create the model process
    model_name = cfg.model.process_module_name
    # model = instantiate_from_name(
    #     model_name, model=model_wcond, **cfg.model.process.kwargs
    # )
    model = instantiate_process_from_registry(model_name, model_wcond, cfg, logger)
    logger.info(f"[model_factory.py] process: {model.__class__.__name__}")
    return model


def get_dummy_logger(name=None):
    logger = logging.getLogger(name)
    logger.handlers = []  # Remove any existing handlers
    logger.propagate = False
    logger.addHandler(logging.NullHandler())
    return logger