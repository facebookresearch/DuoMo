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
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data.emdb_dataloader import EMDBDataset
from src.processors.video_utils import imgdir2video
from src.utils.system_paths import DATA_BASE_PATH, SMPL_TO_LO6D, SMPL_MODEL_DIR, DATA_DIR
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')


def main(dataset_dir: str, example_idx: int=10):
    feat_dir = f"{DATA_DIR}/processed/emdb_features"
    ann_path = f"{DATA_DIR}/processed/emdb_features/emdb2_lod_labels.npz"
    ds = EMDBDataset(ann_path=ann_path, feat_dir=feat_dir, validation_only=False, use_mask=False)

    seqname = [k for k in ds.seq_mapper][example_idx]
    seqrange = ds.seq_mapper[seqname]

    boxes = ds.boxes[seqrange[0]:seqrange[1]]
    cam_int = ds.cam_int[seqrange[0]:seqrange[1]]
    cam_ext = ds.cam_ext[seqrange[0]:seqrange[1]]
    cam_param = {'cam_int': cam_int,
                'cam_ext': cam_ext}

    torch.save(boxes, f'data/emdb_sample_boxes.pt')
    torch.save(cam_param, f'data/emdb_sample_cam.pt')

    imgdir2video(image_dir=f'{dataset_dir}/{seqname}/images',
                output_path=f'data/emdb_sample.mp4')


if __name__ == "__main__":
    tyro.cli(main)