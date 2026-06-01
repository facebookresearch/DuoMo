# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys 
import tyro
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.evaluation import evaluate_emdb, evaluate_rich, evaluate_egobody


def main(dataset: str):
    if dataset == 'emdb1':
        evaluate_emdb(split=1, cfg='configs/emdb.yaml')

    elif dataset == 'emdb2':
        evaluate_emdb(split=2, cfg='configs/emdb.yaml')

    elif dataset == 'rich':
        evaluate_rich(cfg='configs/rich.yaml') 

    elif dataset == 'egobody':
        evaluate_egobody(cfg='configs/egobody.yaml') 

    return

if __name__ == "__main__":
    tyro.cli(main)