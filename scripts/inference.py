# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys 
import cv2
import torch
import tyro
import numpy as np
from pathlib import Path
from typing import Optional
sys.path.append(str(Path(__file__).parent.parent))

from src.inference import MotionDiffusionPipeline as Pipeline
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')


def main(video_path: str, 
        camera_param: Optional[str] = None,
        boxes: Optional[str] = None):

    cam_param = torch.load(camera_param) if camera_param else None
    boxes = torch.load(boxes) if boxes else None

    cfg = 'configs/inference.yaml'
    pipe = Pipeline(cfg)
    pipe(video_path=video_path, cam_param=cam_param, boxes=boxes)
    return

if __name__ == "__main__":
    tyro.cli(main)