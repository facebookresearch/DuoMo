# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch.nn as nn


class InfiniteDataLoader:
    def __init__(self, data_loader):
        self.data_loader = data_loader
        self.data_loader.sampler.epoch = 0
        self.data_iter = iter(self.data_loader)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            data = next(self.data_iter)
        except StopIteration:
            self.data_loader.sampler.epoch += 1
            self.data_iter = iter(self.data_loader)  # Reset the data loader
            data = next(self.data_iter)
        return data


class WarmupAndAnnealLrSchedule:
    def __init__(
        self,
        optimizer,
        initial_learning_rate: float,
        warmpup_steps: int = 500,
        lr_decay_iters=None,  # should be a list of iterations to anneal learning rate
        lr_decay_factor: float = 0.1,
    ):
        self.optimizer = optimizer
        self.initial_learning_rate = initial_learning_rate
        self.warmup_steps = warmpup_steps
        self.lr_decay_iters = [] if lr_decay_iters is None else lr_decay_iters
        self.lr_decay_factor = lr_decay_factor

        # initialize warmup with step 0 (i.e., lr=0)
        self.step(0)

    def step(self, iteration: int):
        """step the learning rate schedule based on the iteration number"""
        # warmup
        if iteration < self.warmup_steps:
            lr = self.initial_learning_rate * iteration / max(1, self.warmup_steps)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

        # LR annealing
        if iteration in self.lr_decay_iters:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] *= self.lr_decay_factor

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


def print_grad(m: nn.Module):
    """debugging helper function to print the gradient of the model"""
    for name, params in m.named_parameters():
        # if torch.isnan(params.grad).any():
        #     print(name)
        #     print(params.grad)
        print(name)
        print(params.grad.abs().sum())
        print(params.requires_grad)
    print("-" * 100)