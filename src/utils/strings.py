# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""random common functions that are just helpful"""

import re
from typing import List

import numpy as np
import torch


def filter_numbers(s: str) -> List[int]:
    """extract all numbers from a string"""
    return [int(s) for s in re.findall(r"\d+", s)]


def list2mat(arr: List, skip: int) -> np.ndarray:
    """convert a list to a matrix"""
    return np.array(arr).reshape(-1, skip)


def bytetensor2ascii(b: torch.Tensor) -> str:
    """convert a byte tensor to an ascii string"""
    return b.detach().cpu().numpy().astype(np.int8).tobytes().decode("ascii")


def ascii2bytetensor(s: str) -> torch.Tensor:
    """convert an ascii string to a byte tensor"""
    b = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
    b = np.copy(b)
    return torch.from_numpy(b).to(torch.uint8)