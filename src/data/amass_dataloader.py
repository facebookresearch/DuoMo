# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .camera_motion import compute_camera_motion 
from ..processors.gvhmr_camera import create_camera_sensor, CameraAugmentorV11


class AMASSDataset(Dataset):
    def __init__(self, ann_path, data_dir, seq_len=200, logger=None, **kwargs):
        self.seq_len = seq_len
        self.data_dir = data_dir
        self.motion_frames = seq_len
        self.motion_files = torch.load(ann_path)
        self.idx2meta = self._get_idx2meta()
        self.seqs = list(self.motion_files.keys())
        self.wham_cam_augmentor = CameraAugmentorV11()

        if logger is not None:
            logger.info(
                f"[amass_dataloader.py] lazy loaded amass with {len(self.idx2meta)} sequences"
            )
            self.logger = logger

    def __len__(self):
        return len(self.idx2meta)


    def __getitem__(self, idx):
        # SMPLX, LOD6
        smplx_joints, lod_verts, body_height = self._load_data(idx)

        # Camera
        width, height, K_fullimg = create_camera_sensor(1000, 1000, 43.3)  # WHAM
        T_w2c = self.wham_cam_augmentor(smplx_joints, self.motion_frames)  # (F, 4, 4)

        cam_ext = T_w2c
        cam_int = K_fullimg.expand(self.motion_frames, -1, -1)
        cam_k = cam_int

        # vertices in cam space
        vw = lod_verts
        R_cw = cam_ext[...,:3,:3]
        t_cw = cam_ext[...,:3,-1:]
        vc = vw @ R_cw.mT + t_cw.mT

        # camera motion
        cam_motion = compute_camera_motion(cam_ext)

        length = torch.tensor(self.seq_len)
        pose2mesh = torch.tensor(0)
        world2cam = torch.tensor(0)
        img_bound = torch.tensor([0, 0, width, height])
        valid = torch.ones([self.seq_len]).long()
        imgfeat = torch.zeros([self.seq_len, 2, 1024])

        v2d = torch.zeros([self.seq_len, 595, 2])

        item = {'dataset': 'amass',
                'imgfeat': imgfeat,
                'body_height': body_height,
                'length': length,
                'cam_k': cam_k,
                'cam_ext': cam_ext[...,:3,:4],
                'pose2mesh': pose2mesh,
                'world2cam': world2cam,
                'lo6d_mesh': vc,
                'lo6d_mesh2d': v2d,
                'img_bound': img_bound,
                'valid': valid,
                'cam_motion': cam_motion}
        
        return item
    

    def _load_data(self, idx):
        seq, start_id = self.idx2meta[idx]
        seqname = os.path.splitext(os.path.basename(seq))[0]
        data = torch.load(f'{self.data_dir}/{seqname}.pt')

        smplx_joints = data['smplx_joints']
        lod_verts = data['lod_verts']
        height = data['height']
        raw_len = len(lod_verts) - start_id

        tgt_len = self.motion_frames
        if tgt_len <= raw_len:
            start = np.random.randint(0, raw_len - tgt_len + 1)
            end = start + tgt_len
        else:  
            start = 0
            end = raw_len

        smplx_joints = smplx_joints[start : end]
        lod_verts = lod_verts[start : end]

        # interpolation will use all possible frames (results in a slow motion)
        if len(lod_verts) < tgt_len:
            smplx_joints = F.interpolate(
                            smplx_joints.permute(2,1,0), 
                            tgt_len, 
                            mode='linear', 
                            align_corners=True
                            ).permute(2,1,0)
            lod_verts = F.interpolate(
                            lod_verts.permute(2,1,0), 
                            tgt_len, 
                            mode='linear', 
                            align_corners=True
                            ).permute(2,1,0)


        return smplx_joints, lod_verts, height
    

    def _get_idx2meta(self):
        # We expect to see the entire sequence during one epoch,
        # so each sequence will be sampled max(SeqLength // MotionFrames, 1) times
        seq_lengths = []
        idx2meta = []

        # Skip too-long idle-prefix
        motion_start_id = {}
        for vid in self.motion_files:

            seq_length = self.motion_files[vid]["pose"].shape[0]
            start_id = motion_start_id[vid] if vid in motion_start_id else 0
            seq_length = seq_length - start_id
            if seq_length < 100:  # Skip clips that are too short
                continue
            num_samples = max(seq_length // self.motion_frames, 1)
            seq_lengths.append(seq_length)
            idx2meta.extend([(vid, start_id)] * num_samples)
        
        return idx2meta


    @staticmethod
    def get_img_bound(W=1000, H=1000):
        """
        Given original image width (W) and height (H), img bound
        [x_min, y_min, x_max, y_max].

        The output is in the original image coordinate space.
        """

        return [0, 0, W, H]