# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
from torch.utils.data import Dataset

from .amass_dataloader import AMASSDataset
from .bedlan_dataloader import BedlamDataset
from .threedpw_dataloader import ThreedpwDataset


class MixedDataset(Dataset):
    """
    A dataset that mixes multiple datasets with a specified sampling ratio,
    ensuring all samples are used in each epoch. It is compatible with
    PyTorch's DistributedSampler for multi-GPU training.

    Args:
        datasets (list): A list of PyTorch Dataset objects.
        partition (list): A list of floats representing the desired sampling
                          ratio for each dataset.
    """
    def __init__(self, dataset_names, dataset_ratio, dataset_kwargs, logger=None):
        
        datasets = []
        for dn in dataset_names:
            kwargs = dataset_kwargs[dn]
            if dn == 'amass':
                ds = AMASSDataset(logger=logger, 
                                    **kwargs)
            elif dn == 'bedlam':
                ds = BedlamDataset(logger=logger, 
                                        **kwargs)
            elif dn == '3dpw':
                ds = ThreedpwDataset(logger=logger, 
                                    **kwargs) 
            else:
                raise ValueError(f"Dataset not available: {dn}.")

            datasets.append(ds)

        self.datasets = datasets
        self.partition = np.array(dataset_ratio) / sum(dataset_ratio)
        self.dataset_lengths = [len(ds) for ds in self.datasets]
        self.total_length = sum(self.dataset_lengths)

        # Calculate the number of repeats for each dataset
        num_repeats = (self.total_length * self.partition) / self.dataset_lengths
        scaled_repeats = num_repeats / np.min(num_repeats)
        target_repeats = np.round(scaled_repeats).astype(int)
        
        self.indices = []
        for i, (ds, repeats) in enumerate(zip(self.datasets, target_repeats)):
            # Repeat the indices of each dataset
            for r in range(repeats):
                for j in range(len(ds)):
                    self.indices.append((i, j))
        
        # The actual length of the mixed dataset
        self.length = len(self.indices)


    def __len__(self):
        return self.length


    def __getitem__(self, index):
        dataset_idx, sample_idx = self.indices[index]
        return self.datasets[dataset_idx][sample_idx]


    def get_datamatrix(self, **kwargs):
        return 