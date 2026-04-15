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


def main(video_path: str, camera_poses: Optional[str] = None):
    if camera_poses is not None:
        cam_ext = np.load(camera_poses)
        cam_ext = torch.from_numpy(cam_ext)
    else:
        cam_ext = None

    cfg = 'configs/inference.yaml'
    pipe = Pipeline(cfg)
    pipe(video_path=video_path, cam_ext=cam_ext)
    return

if __name__ == "__main__":
    tyro.cli(main)