# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
from abc import abstractmethod
from typing import Optional

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from .. import utils
from ..utils import config
from ..utils import distrib as dist
from ..data.dataloader_factory import create_mixed_dl
from ..models.model_factory import create_model as create_model_from_factory
from ..trainers.trainer_factory import create_trainer as create_trainer_from_factory
from ..utils.fixseed import fixseed
from ..utils.logger import setup_logger

torch._dynamo.config.cache_size_limit = 128
torch.set_float32_matmul_precision("high")


class BaseRecipe:
    def __init__(
        self,
        launcher: str = "slurm",
        port: int = 29500,
        test_mode: bool = False,
        ckpt: Optional[str] = None,
    ):
        """
        Base class for all recipes.
        A recipe is responsible for loading data, defining the model, loss function,
        optimizer, and training loop.

        The config can be accessed as self.cfg.

        Args:
            launcher: launcher to use for distributed training (slurm or pytorch)
            port: port to use for distributed training
            test_mode: whether to run in test mode
                (e.g., for debugging or single-node inference)
            ckpt: path to checkpoint to load from, if any
        """
        self.launcher = launcher
        self.port = port
        self.test_mode = test_mode
        self.ckpt = ckpt

        # load default config and override with config file and
        # /or command line arguments if provided

        args = OmegaConf.from_cli()
        if test_mode or ("config" in args and os.path.exists(args.config)):
            # dont do any merging if config is provided
            print(f"loading config from file: {args.config}")
            self.cfg = OmegaConf.load(args.config)
        else:
            self.cfg = utils.config.Config(self.default_config()).get()

        # set ddp
        try:
            ddp_conf = self.cfg.trainer.get("ddp", False) and not test_mode
        except Exception as e:
            ddp_conf = False
            print(f"failed to get ddp config with error {e}")
        ddp_conf = {"trainer": {"ddp": ddp_conf}}
        self.cfg = utils.config.merge(self.cfg, ddp_conf)

        # fix seed for random number generators if seed is provided
        if "seed" in self.cfg:
            fixseed(self.cfg.seed)

        # initialize ddp and setup logger
        log_dir = os.path.join(self.cfg.artifacts_dir, "logs")
        if self.cfg.trainer.ddp:
            dist.init_ddp(launcher=launcher, port=port)
            self.logger = setup_logger(log_dir, dist.get_global_rank())
        else:
            self.logger = setup_logger(log_dir, 0)

        # ensure artifacts directory exists and save config
        if "artifacts_dir" not in self.cfg:
            raise Exception("config must contain artifacts_dir")
        elif not test_mode:
            os.makedirs(self.cfg.artifacts_dir, exist_ok=True)
            utils.config.save(
                os.path.join(self.cfg.artifacts_dir, "config.yaml"), self.cfg
            )

        self.logger.info(f"using artifacts directory: {self.cfg.artifacts_dir}")

    @abstractmethod
    def default_config(self):
        """
        returns a dict with the default config
        Override for your recipe
        """
        raise NotImplementedError("abstract method")

    @abstractmethod
    def run(self):
        """
        runs the recipe (e.g, instantiate dataloaders, model, trainer, etc.)
        Override for your recipe
        """
        raise NotImplementedError("abstract method")


class BaseModelRecipe(BaseRecipe):
    def __init__(
        self,
        launcher: str = "slurm",
        port: int = 29500,
        test_mode: bool = False,
        ckpt: Optional[str] = None,
    ):
        """
        Base class for most model training recipes
        Here, we are defining a general API for the `run()` function, which will have
        more structure than the BaseRecipe class. This involves having a dataloader,
        model, loss, optimizer, and trainer set up in a specific way.
        If you are training a generative model, you will most likely want to inherit
        from this class.

        Args:
            launcher: launcher to use for distributed training (slurm or pytorch)
            port: port to use for distributed training
            test_mode: whether to run in test mode
                (e.g, for debugging or single-node inference)
            ckpt: path to checkpoint to load from, if any
        """
        super().__init__(launcher, port, test_mode, ckpt)

    def run(self):
        self.logger.info(f"Running {self.__class__.__name__} recipe.")

        # create dataloaders
        train_dl, val_dl = create_mixed_dl(
            self.cfg, train=not self.test_mode, logger=self.logger
        )

        # create and estimate states for preprocessor
        preprocessor = self.define_preprocessors()
        self.logger.info("Loading/estimating preprocessor.")
        preprocessor.estimate_or_load(
            train_dl.dataset.get_datamatrix,
            f"{self.cfg.artifacts_dir}/preprocessors.pt",
            n=self.cfg.preprocessors.get("n", 10_000),
            stats_on_sequence=self.cfg.preprocessors.get("stats_on_sequence", False),
        )
        # create model
        model = self.create_model()
        num_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"model parameters: {num_train_params}")

        # create trainer and load checkpoint if exists
        trainer = self.create_trainer(model, train_dl, val_dl, preprocessor)

        # call into train or validate function
        if self.test_mode:
            self.logger.info("[NOTE] Running validation only")
            with torch.no_grad():
                trainer._validate_and_log(test_mode=True)
        else:
            trainer.train()

        self.logger.info("Finished recipe.")

    def create_model(self):
        """
        Creates the model for the recipe. Default implementation uses the model factory.
        Override for your recipe if you need custom logic.
        """
        model = create_model_from_factory(self.cfg, logger=self.logger)
        return model

    def create_trainer(self, model, train_dl, val_dl, preprocessor):
        """
        Creates the trainer for the recipe. Default uses the trainer factory.
        If a checkpoint exists in the artifacts directory, it will be loaded.
        Override for your recipe if you need custom logic.
        """
        trainer = create_trainer_from_factory(
            self.cfg, model, train_dl, val_dl, preprocessor, logger=self.logger
        )
        ckpt_dir = f"{self.cfg.artifacts_dir}/cuda0/checkpoints/"
        trainer.check_and_load_checkpoint(ckpt_dir, ckpt_path=self.ckpt)
        return trainer

    @abstractmethod
    def define_preprocessors(self) -> nn.Module:
        """
        Defines the preprocessor for the model.
        If not processing is necessary, just set as empty chain.
        """
        raise NotImplementedError("Need to define the preprocessors for model training")