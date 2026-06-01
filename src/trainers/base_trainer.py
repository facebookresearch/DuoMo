# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import time
from abc import abstractmethod
from datetime import timedelta
from logging import Logger
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import tqdm
from ..utils import distrib as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from .tools import InfiniteDataLoader, WarmupAndAnnealLrSchedule
from ..utils.data_transforms import FeatureHandler
from ..utils.enums import FeatName
from ..utils.io import find_latest_ckpt, format_and_move_data
from ..utils.logger import WanDBWriter
from torch.amp import autocast, GradScaler


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_dl: DataLoader,
        val_dl: DataLoader,
        preprocessor: nn.Module,
        cfg: OmegaConf,
        logger: Logger,
    ):
        """Generic trainer class for training a model"""
        self.train_dataloader = InfiniteDataLoader(train_dl)
        self.val_dataloader = InfiniteDataLoader(val_dl)
        self.logger = logger
        self.scaler = GradScaler()  # for mixed precision training

        # get all the relevant parameters from the cfg before setting up the model
        self._set_base_cfg_params(cfg)
        if self.ddp:
            self.device = dist.get_local_rank()
            self.is_main_process = dist.is_main_process()
            self.global_rank = dist.get_global_rank()
            self.artifacts_dir = f"{self.artifacts_dir}/cuda{self.global_rank}"
            self.logger.info(f"{self.device}: ddp enabled --> {self.artifacts_dir}")
            self.logger.info(f"is_main_process: {self.is_main_process}")
        else:
            self.device = cfg.trainer.get("device", "cuda:0")
            self.is_main_process = True
            self.global_rank = 0

        # move modules to device
        self.preprocessor = self._model_to_gpu(preprocessor).eval()
        self.model = self._model_to_gpu(model, ddp_wrapper=True).train()

        # creating artifact directories
        os.makedirs(f"{self.artifacts_dir}/checkpoints", exist_ok=True)
        os.makedirs(f"{self.artifacts_dir}/logs", exist_ok=True)
        os.makedirs(f"{self.artifacts_dir}/viz", exist_ok=True)

        # set up optimizers and initialize parameters
        self.optimizer = torch.optim.AdamW(
            filter(lambda x: x.requires_grad, self.model.parameters()),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-9,
        )

        self.lr_scheduler = WarmupAndAnnealLrSchedule(
            optimizer=self.optimizer,
            initial_learning_rate=self.learning_rate,
            warmpup_steps=self.warmup_steps,
            lr_decay_iters=self.lr_decay_iters,
            lr_decay_factor=self.lr_decay_factor,
        )

        self.start_iteration = 1
        self.iter = 1
        self.writer = None
        self.train_start_time = None
        self.last_log_time = time.time()
        self.cfg = cfg

    def _model_to_gpu(self, model, ddp_wrapper: bool = False):
        if ddp_wrapper:
            if self.ddp:
                model = DDP(
                    model.to(self.device),
                    device_ids=[self.device],
                    find_unused_parameters=True
                )
            else:
                model = nn.DataParallel(model.to(self.device))
        else:
            model = model.to(self.device)
        return model

    def _set_base_cfg_params(self, cfg: OmegaConf) -> None:
        """helper function to load all the trainer parameters from the cfg"""
        # general params
        self.artifacts_dir = cfg["artifacts_dir"]
        self.samples = cfg.get("samples", 1)
        self.save_frequency = cfg.trainer.get("save_frequency", 5000)
        self.val_frequency = cfg.trainer.get("val_frequency", 1000)

        # feature params
        self.feature_handler = FeatureHandler(cfg.trainer.get("operating_features", []))

        # optimization params
        self.learning_rate = cfg.trainer["learning_rate"]
        self.num_iterations = cfg.trainer["num_iterations"]
        self.warmup_steps = cfg.trainer.get("warmup_steps", 0)
        self.lr_decay_iters = cfg.trainer.get("lr_decay_iters", [])
        self.lr_decay_factor = cfg.trainer.get("lr_decay_factor", 0.1)
        self.weight_decay = cfg.trainer.get("weight_decay", 0.0)
        self.print_frequency = cfg.trainer.get("print_frequency", 100)
        self.ddp = cfg.trainer.get("ddp", False)

    def _train_and_log(self):
        """take one train step and log the results"""
        if self.train_start_time is None:
            self.train_start_time = time.time()

        data = next(self.train_dataloader)
        data = format_and_move_data(data, device=self.device, dtype=torch.float32)

        # NOTE: train step needs to be implemented in the child class
        output = self.train_step(data)

        self.writer.add_scalar("loss", output["loss"], self.iter)

        if "metrics" in output.keys():
            if self.iter % self.print_frequency == 0:
                # iteration time
                itps = self.print_frequency / (time.time() - self.last_log_time)
                self.last_log_time = time.time()

                # total time and estimated remaining runtime
                runtime = timedelta(seconds=int(time.time() - self.train_start_time))
                remaining = timedelta(
                    seconds=int((self.num_iterations - self.iter) / itps)
                )

                # log metrics
                for k, v in output["metrics"].items():
                    self.writer.add_scalar(k, v, self.iter)
                    self.logger.info(
                        f"[train | cuda{self.device} | {self.iter:>7}/{self.num_iterations:>7} | {itps:.2f}it/s | time: {runtime} | remaining: {remaining}] {k}: {v:.4f}"  # noqa
                    )

        return output["loss"]

    def _validate_and_log(self, test_mode: bool = False):
        """take one validation step and log the results"""
        for _ in range(1):
            val_data = next(self.val_dataloader)
            val_data = format_and_move_data(
                val_data, device=self.device, dtype=torch.float32
            )

            # NOTE: train step needs to be implemented in the child class
            output = self.val_step(
                val_data, test_mode=test_mode, num_samples=self.samples
            )

            # log the results
            self.writer.add_scalar("val_loss", output["loss"], self.iter)
            if "metrics" in output.keys():
                if self.iter % self.print_frequency == 0:
                    for k, v in output["metrics"].items():
                        self.writer.add_scalar(f"val_{k}", v, self.iter)

    def _save_checkpoint(self, iteration: int) -> None:
        """save the checkpoint to the artifacts directory"""
        if self.is_main_process:
            filename = f"iter-{iteration:07d}.pt"
            torch.save(
                {
                    "iteration": iteration,
                    "model_state_dict": self.model.module.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                },
                f"{self.artifacts_dir}/checkpoints/{filename}",
            )

    def _load_checkpoint(
        self, checkpoint: str, finetune: bool = False, finetune_lr: float = 1e-6
    ) -> None:
        """load a pretrained checkpoint from filename"""
        map_location = f"cuda:{self.device}" if self.ddp else self.device
        ckpt = torch.load(checkpoint, map_location=map_location)
        self.logger.info(
            f"{self.device}: [base_trainer.py] loaded ckpt: \
            {checkpoint} to {map_location}",
        )
        self.start_iteration = ckpt["iteration"] + 1
        self.iter = self.start_iteration
        self.model.module.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        # for fine-tuning, set the learning rate to very small
        if finetune:
            self.logger.info(
                f"{self.device}: [base_trainer.py] setting lr to \
                {finetune_lr} for finetuning",
            )
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = finetune_lr

    def check_and_load_checkpoint(
        self, ckpt_dir: str, ckpt_path: Optional[str] = None
    ) -> None:
        """Check if ckpt exists, if yes then load, else find the latest ckpt and load it
        Args:
            ckpt_dir: directory to look for checkpoints
            ckpt_path: if specified, load this checkpoint instead of looking for latest
                (this takes presidence over ckpt_dir if it is specified)
        """
        if ckpt_path is not None or os.path.exists(ckpt_dir):
            # if ckpt is not specified, potentially try to load it in
            if ckpt_path is None:
                ckpt_path = find_latest_ckpt(ckpt_dir)
            # if we found a ckpt, load it
            if ckpt_path is not None:
                self.logger.info(f"loading latest checkpoint: {ckpt_path}")
                self._load_checkpoint(ckpt_path)
            else:
                self.logger.info("no checkpoint found, starting from scratch")

    def train(self) -> None:

        """create tensorboard when training start"""
        if self.cfg.get("use_wandb", False):
            self.writer = WanDBWriter(self.cfg, f"{self.artifacts_dir}/wandb/")
        else:
            self.writer = SummaryWriter(f"{self.artifacts_dir}/logs/")

        """generic training loop"""
        # training loop
        self.model.to(self.device).to(dtype=torch.float32)
        self.logger.info("[base_trainer.py] starting training")

        iter_range = tqdm.tqdm(range(self.start_iteration, self.num_iterations + 1))
        for self.iter in iter_range:
            # one full training step with logging
            loss = self._train_and_log()

            if not self.ddp:
                iter_range.set_description(f"{loss:.4f}")

            # validation over full batch (unless validate method is overridden)
            if self.iter == 1 or self.iter % self.val_frequency == 0:
                with torch.no_grad():
                    self._validate_and_log()

            # save checkpoint and make sure to flush tensorboard writer
            if self.iter % self.save_frequency == 0:
                self._save_checkpoint(self.iter)
                self.writer.flush()

            # update variables
            self.lr_scheduler.step(self.iter)
            self.iter += 1

        self._save_checkpoint(self.num_iterations)
        self.writer.close()

        if self.ddp:
            dist.destroy_process()

    @abstractmethod
    def train_step(self, data):
        """
        train step for the model
        Args:
            data: Dict[str, torch.Tensor] containing the input data
        Returns:
            output: dict of the form
                    {
                        "loss": float,
                        "metrics": Dict[str, float]
                    },
                    where metrics is optional
        """
        raise NotImplementedError()

    @abstractmethod
    def val_step(
        self,
        data: Dict[str, torch.Tensor],
        test_mode: bool = False,
        num_samples: int = 3,
    ):
        """
        validation step for the model
        Args:
            data: Dict[str, torch.Tensor] containing the input data
            test_mode: bool whether or not we are running only during inference
            num_samples: int number of samples to generate
        Returns:
            output: dict of the form
                    {
                        "loss": float,
                        "metrics": Dict[str, float]
                    },
                    where metrics is optional
        """
        raise NotImplementedError()


class GenerativeTrainer(Trainer):
    def __init__(
        self,
        model: nn.Module,
        train_dl: DataLoader,
        val_dl: DataLoader,
        preprocessor: nn.Module,
        cfg: OmegaConf,
        logger: Logger,
    ):
        """Generic trainer for generative models; handles logic for multiple sampling"""
        super().__init__(model, train_dl, val_dl, preprocessor, cfg, logger)

        # TODO: need to clean this up ideally the full output list is one thing. skyeet!
        ptr_kwargs = cfg.model.backbone.kwargs.operating_features_kwargs
        self.output_dim_list = [ptr_kwargs[i].input_dim for i in range(len(ptr_kwargs))]
        self.apply_latent = cfg.get("latent", None) is not None

        # specific changes from base config given base trainer
        self.feature_handler.dynamic_version = cfg.trainer.get("feature_handler", None)
        self.step_threshold = 5_000

    def _set_losses(self, cfg: OmegaConf) -> None:
        """ Specific Losses """
        raise NotImplementedError()

    def _get_mse_losses(
        self,
        pred: torch.Tensor | List[torch.Tensor],
        x0: torch.Tensor | List[torch.Tensor],
        data: Dict[str, torch.Tensor] = None,
        **kwargs,
    ):
        """ Compute Specific Losses """
        raise NotImplementedError()

    def train_step(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        self.model.train()
        self.optimizer.zero_grad()

        # process data and gather to input to the model
        data = self.preprocessor(data)
        gt = self.feature_handler.gather(data)

        with autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = self.prepare_inputs_and_run_model(gt=gt, data=data)
            loss, loss_dict = self._get_mse_losses(
                pred,
                gt,
                lengths=data.get(FeatName.LENGTH.v, None),
                masks=data.get(FeatName.MISSING.v, None),
                data=data,
            )

        self.scaler.scale(loss).backward()  # loss.backward()

        self.scaler.unscale_(self.optimizer)  # unscale before clipping
        nn.utils.clip_grad_norm_(self.model.module.parameters(), 1.0)

        self.scaler.step(self.optimizer)  # self.optimizer.step()
        self.scaler.update()
        return {"loss": loss.item(), "metrics": loss_dict}

    def train_step_full(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        self.model.train()
        self.optimizer.zero_grad()

        # process data and gather to input to the model
        data = self.preprocessor(data)
        gt = self.feature_handler.gather(data)

        pred = self.prepare_inputs_and_run_model(gt=gt, data=data)
        loss, loss_dict = self._get_mse_losses(
            pred,
            gt,
            lengths=data.get(FeatName.LENGTH.v, None),
            masks=data.get(FeatName.MISSING.v, None),
        )

        loss.backward()
        nn.utils.clip_grad_norm_(self.model.module.parameters(), 1.0)
        self.optimizer.step()
        
        return {"loss": loss.item(), "metrics": loss_dict}

    @abstractmethod
    def prepare_inputs_and_run_model(
        self, gt: torch.Tensor | List[torch.Tensor], data: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """one forward pass through model during train time;
        from prepration of conditioning + model inputs
        Args:
            gt: torch.Tensor B x T x F, the clean motion
            data: Dict[str, torch.Tensor], the data for the model including conditioning
        Returns:
            pred: torch.Tensor, the predicted motion B x T x F
        """
        raise NotImplementedError("need to implement prepare and run model")

    @abstractmethod
    def prepare_inputs_and_run_solver(
        self,
        gt: torch.Tensor,
        data: Dict[str, torch.Tensor],
        shape: Tuple[int,],
    ) -> torch.Tensor:
        """one forward pass through model during val/test time;
        from prepration of conditioning + model inputs
        Args:
            gt: torch.Tensor B x T x F, the clean motion
            data: Dict[str, torch.Tensor], the data for the model including conditioning
        Returns:
            pred: torch.Tensor, the predicted motion B x T x F
        """
        raise NotImplementedError("need to implement prepare and run solver")