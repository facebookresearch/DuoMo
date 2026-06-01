# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from logging import Logger

from . import emdb_dataloader as emdb_dl
from . import mixed_dataloader as mixed_dl

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


def create_mixed_dl(cfg: OmegaConf, train: bool, logger: Logger, shuffle: bool=True):
    """create a dataloader module based on the name provided
    Args:
        cfg (OmegaConf): config object to load the dataset parameters from
        train (bool): whether to create a train (with val) or test dataloader
    """
    dataset_name = cfg.data.get("dataset", None)
    module_name = cfg.data.module_name
    num_workers = cfg.data.num_workers
    batch_size = cfg.data.batch_size
    ddp = cfg.trainer.get("ddp", False) if "trainer" in cfg else False

    train_instantiator = mixed_dl.MixedDataset
    val_instantiator  =  emdb_dl.EMDBDataset

    if ddp:
        shuffle = False
    elif train or shuffle:
        shuffle = True

    dl_kwargs = {
        "prefetch_factor": 10 if num_workers > 0 else None,
        "num_workers": num_workers,
        "persistent_workers": True if num_workers > 0 else False,
        "shuffle": shuffle,
        "batch_size": batch_size,
        "pin_memory": True,
    }

    train_kwargs = OmegaConf.to_container(cfg.data.train_kwargs)
    val_kwargs = OmegaConf.to_container(cfg.data.val_kwargs)

    if train:
        # training split
        train_ds = train_instantiator(dataset_names=cfg.data.dataset,
                                      dataset_ratio=cfg.data.dataset_ratio,
                                      dataset_kwargs=train_kwargs,
                                      logger=logger,)
        train_sampler = DistributedSampler(train_ds) if ddp else None
        train_dl = DataLoader(
            train_ds,
            collate_fn=mixed_collate,
            sampler=train_sampler,
            **dl_kwargs,
        )

        # validation split
        val_ds = val_instantiator(**val_kwargs)
        # val_sampler = DistributedSampler(val_ds, shuffle=False) if ddp else None
        val_sampler = None
        val_dl = DataLoader(val_ds, sampler=val_sampler, batch_size=16, num_workers=4, 
                            persistent_workers=True, pin_memory=True)
        
        return train_dl, val_dl
    else:
        raise(NotImplementedError)


def mixed_collate(batch):
    all_keys = set(k for sample in batch for k in sample.keys())
    collated = {}

    for k in all_keys:
        values = [sample.get(k, None) for sample in batch]
        # find first non-None to decide how to collate
        first = next((v for v in values if v is not None), None)

        if isinstance(first, str):
            # keep strings as a list
            collated[k] = values
        elif isinstance(first, torch.Tensor):
            # stack only the available tensors (skip None)
            present = [v for v in values if v is not None]
            if present:  # only add if something to stack
                collated[k] = torch.stack(present)
        else:
            # keep as list for anything else (or if you mix types)
            collated[k] = values

    return collated