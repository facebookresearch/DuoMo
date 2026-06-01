# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import os
import cv2
import torch
import joblib
from torch.utils.data import Dataset
from collections import defaultdict
from pycocotools import mask as masktool
from src.utils.rotation_conversions import quaternion_to_matrix
from smplx import SMPLLayer as SMPL
from ..utils.system_paths import DATA_BASE_PATH, SMPL_TO_LO6D, SMPL_MODEL_DIR


def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

class EMDBDataset(Dataset):
    """
    EMDB Dataset Class 
    """

    def __init__(self, ann_path, feat_dir, seq_len=200, validation_only=False, use_mask=False):
        super(EMDBDataset, self).__init__()
        self.data_file = ann_path
        self.feat_dir = feat_dir
        self.seq_len = seq_len
        self.smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g) for g in ['neutral', 'male', 'female']}
        self.smpl = self.smpls['neutral']
        self.use_mask = use_mask
        self.dilation = 10

        lod_mapping = joblib.load(SMPL_TO_LO6D)
        self.smpl2lod = torch.sparse_coo_tensor(*lod_mapping['smpl_to_lod_595']).to_dense()

        # Grab necessary data
        data = dict(np.load(self.data_file, allow_pickle=True))
        self.imgnames = data['imgnames']
        self.genders = data['genders']
        self.boxes = tt(data['boxes'])
        self.cam_int = tt(data['cam_int'])
        self.cam_ext = tt(data['cam_ext'])
        self.smpl_betas = tt(data['smpl_betas'])
        self.smpl_poses = tt(data['smpl_body_poses'])
        self.smpl_grots = tt(data['smpl_grots_cam'])
        self.smpl_trans = tt(data['smpl_trans_cam'])
        self.lod_mesh2d = tt(data['lod_mesh2d_vitpose'])
        self.valid = tt(data['valid'])
        self.pred_cams = torch.load(f"{feat_dir}/pred_camera.pt", weights_only=False)

        # Build chunk mapper
        self.index_mapper = self.build_k_frame_mapper(self.imgnames, self.seq_len)
        self.seq_mapper = self.get_sequence_index_map(self.imgnames)
        self.img_feat = self.load_img_feat()

        # Valuation only
        if validation_only:
            self.index_mapper = self.index_mapper[::5]
        
        if use_mask:
            self.masks = data['masks']
    
    def __len__(self, ):
        return len(self.index_mapper)
    
    def __getitem__(self, index):
        sidx, eidx = self.index_mapper[index]
        gender = self.genders[sidx]
        valid = self.valid[sidx: eidx]
        cam_int = self.cam_int[sidx: eidx]
        cam_ext = self.cam_ext[sidx: eidx]
        lo6d_mesh2d = self.lod_mesh2d[sidx: eidx]
        imgfeat = self.img_feat[sidx: eidx]

        if self.use_mask:
            masks = self.masks[sidx: eidx]
            masks = [masktool.decode(m) for m in masks]
            masks = [self.dilate_mask(m, dilation=self.dilation) for m in masks]
            masks = np.stack(masks)
            lo6d_mesh2d = self.mask_keypoints_conf(lo6d_mesh2d, masks)

        lo6d_mesh2d = lo6d_mesh2d.flatten(-2,-1)
        
        # Camera space SMPL parameters
        smpl_out = self.smpls[gender](
            global_orient = self.smpl_grots[sidx: eidx],
            body_pose = self.smpl_poses[sidx: eidx],
            betas = self.smpl_betas[sidx: eidx],
            transl = self.smpl_trans[sidx: eidx]
        )
        smpl_verts = smpl_out.vertices
        smpl_joints = self.smpl.J_regressor @ smpl_verts

        betas_out = self.smpls[gender](betas = self.smpl_betas[[sidx]])
        betas_verts = betas_out.vertices[0]
        height = (betas_verts[:, 1].max() - 
                  betas_verts[:, 1].min())

        # Compute Camera Motion
        cam_motion = self.compute_camera_motion(cam_ext)

        item = {'imgfeat': imgfeat,
                'body_height': height,
                'smpl_verts': smpl_verts,
                'smpl_joints': smpl_joints,
                'cam_k': cam_int,
                'cam_ext': cam_ext,
                'lo6d_mesh2d': lo6d_mesh2d,
                'valid': valid,
                'cam_motion': cam_motion}
        
        
        return item
    
    def load_img_feat(self, ):
        img_feat = []
        seqs = [k.replace('/', '_') for k in self.seq_mapper]

        feat_data = f'{self.feat_dir}/emdb_vit_v4.pt'
        feat_data = feat_data.replace('vit_v4', 'phmr')
        feat_data = torch.load(feat_data)
        
        for seq in seqs:
            imgfeat = feat_data[seq]['features']
            img_feat.append(imgfeat)
        
        img_feat = torch.concat(img_feat, dim=0)

        return img_feat
    
    @staticmethod
    def compute_camera_motion(cam_ext):
        # camera motion
        R_cw = cam_ext[..., :3, :3]
        t_cw = cam_ext[..., :3, -1:]

        R_wc = R_cw.mT
        t_wc = - R_cw.mT @ t_cw

        R_wc0 = R_wc[0]
        t_wc0 = t_wc[0]
        R_0c = R_wc0.mT @ R_wc
        t_0c = R_wc0.mT @ (t_wc - t_wc0)
        cam_motion = torch.cat([R_0c, t_0c], dim=-1)
       
        return cam_motion
    
    def get_sequence(self, index, gt_2d=False):
        seq = [k for k in self.seq_mapper][index]
        sidx, eidx = self.seq_mapper[seq]
        
        gender = self.genders[sidx]
        valid = self.valid[sidx: eidx]
        cam_int = self.cam_int[sidx: eidx]
        cam_ext = self.cam_ext[sidx: eidx]
        lo6d_mesh2d = self.lod_mesh2d[sidx: eidx]
        imgfeat = self.img_feat[sidx: eidx]

        cam_motion = self.compute_camera_motion(cam_ext)
        has_cam_motion = torch.tensor(1)

        # SLAM cam_motion
        seqname = os.path.basename(seq)
        pred_cam = self.pred_cams[seqname]
        traj = pred_cam['traj']
        scale = pred_cam['est_scale']
        pred_camt = torch.tensor(traj[:, :3]) * scale
        pred_camq = torch.tensor(traj[:, 3:])
        pred_camr = quaternion_to_matrix(pred_camq[:,[3,0,1,2]])
        pred_R_wc = pred_camr.cuda()
        pred_t_wc = pred_camt.cuda()

        pred_R_cw = pred_R_wc.mT
        pred_t_cw = - pred_R_wc.mT @ pred_t_wc[...,None]
        pred_cam_ext = torch.cat([pred_R_cw, pred_t_cw], dim=-1)
        pred_cam_motion = self.compute_camera_motion(pred_cam_ext)

        if self.use_mask:
            masks = self.masks[sidx: eidx]
            masks = [masktool.decode(m) for m in masks]
            masks = [self.dilate_mask(m, dilation=self.dilation) for m in masks]
            masks = np.stack(masks)
            lo6d_mesh2d = self.mask_keypoints_conf(lo6d_mesh2d, masks)

        smpl_out = self.smpls[gender](
            global_orient = self.smpl_grots[sidx: eidx],
            body_pose = self.smpl_poses[sidx: eidx],
            betas = self.smpl_betas[sidx: eidx],
            transl = self.smpl_trans[sidx: eidx]
        )
        smpl_verts = smpl_out.vertices
        smpl_joints = self.smpl.J_regressor @ smpl_verts

        betas_out = self.smpls[gender](betas = self.smpl_betas[[sidx]])
        betas_verts = betas_out.vertices[0]
        height = (betas_verts[:, 1].max() - 
                  betas_verts[:, 1].min())

        item = {'imgfeat': imgfeat,
                'body_height': height,
                'smpl_verts': smpl_verts,
                'smpl_joints': smpl_joints,
                'cam_k': cam_int,
                'cam_ext': cam_ext,
                'lo6d_mesh2d': lo6d_mesh2d,
                'valid': valid,
                'cam_motion': cam_motion,
                'pred_cam_motion': pred_cam_motion,
                'has_cam_motion': has_cam_motion}
        
        if gt_2d:
            lod = self.smpl2lod @ smpl_verts
            lod2d = lod @ cam_int.mT
            lod2d = lod2d / (lod2d[..., -1:] + 1e-12) # last coordiante as confidence
            item['lo6d_mesh2d']  = lod2d

        return item
    

    @staticmethod
    def get_sequence_index_map(image_list):
        seq_map = {}
        current_seq = None
        start_idx = 0

        for idx, path in enumerate(image_list):
            parts = path.split('/')
            seq_name = '/'.join(parts[:2])  # e.g., P1/14_outdoor_climb

            if seq_name != current_seq:
                if current_seq is not None:
                    # Save previous sequence info
                    seq_map[current_seq] = (start_idx, idx)
                current_seq = seq_name
                start_idx = idx

        # Add the last sequence
        if current_seq is not None:
            seq_map[current_seq] = (start_idx, len(image_list))

        return seq_map

    @staticmethod
    def build_k_frame_mapper(image_paths: np.ndarray, k: int):
        # Step 1: Group indices by sequence
        seq_to_indices = defaultdict(list)
        for idx, path in enumerate(image_paths):
            seq_name = path.split('/')[1]  # e.g., '14_outdoor_climb'
            seq_to_indices[seq_name].append(idx)
        
        # Step 2: Build mapper: list of (start_idx, end_idx) tuples
        index_mapper = []
        for indices in seq_to_indices.values():
            indices = sorted(indices)  # sort by frame order
            num_chunks = len(indices) // k
            for i in range(num_chunks):
                start = indices[i * k]
                end = indices[(i + 1) * k]
                index_mapper.append((start, end))
        
        return index_mapper
    

    @staticmethod
    def mask_keypoints_conf(keypoints, masks):
        """
        Zero out confidence for keypoints outside the valid mask.

        Args:
            keypoints: Tensor of shape [B, K, 3] (x, y, conf)
            masks: Tensor or np.ndarray of shape [B, H, W] with binary values

        Returns:
            Updated keypoints with confidence set to zero where invalid.
        """
        if isinstance(masks, np.ndarray):
            masks = torch.from_numpy(masks)

        masks = masks.bool()  # ensure binary mask
        B, K, _ = keypoints.shape
        H, W = masks.shape[1:]

        # Check if original coordinates were in-bounds
        in_bounds = (keypoints[:, :, 0] >= 0) & (keypoints[:, :, 0] < W) & \
                    (keypoints[:, :, 1] >= 0) & (keypoints[:, :, 1] < H)
        
        # Round and clamp keypoint coordinates
        x = keypoints[:, :, 0].long().clamp(0, W - 1)
        y = keypoints[:, :, 1].long().clamp(0, H - 1)

        # Use gather to index mask at (x, y)
        batch_idx = torch.arange(B).view(B, 1).expand(B, K)
        valid = torch.zeros(B, K, dtype=torch.bool, device=keypoints.device)

        valid[in_bounds] = masks[batch_idx[in_bounds], y[in_bounds], x[in_bounds]]

        # Zero out confidence
        keypoints = keypoints.clone()
        keypoints[:, :, 2] *= valid.to(keypoints.dtype)

        return keypoints
    
    @staticmethod
    def dilate_mask(mask, dilation=3):
        """Dilate binary mask to preserve edge keypoints."""
        kernel = np.ones((dilation, dilation), np.uint8)
        return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)

    @staticmethod
    def zero_out_of_bounds_keypoints(keypoints, width=1440, height=1920):
        """
        Zero out keypoints and confidence if they are outside the image bounds.

        Args:
            keypoints (torch.Tensor): [N, K, 3] array, where last dim is (x, y, conf)
            width (int): Image width
            height (int): Image height

        Returns:
            torch.Tensor: Modified keypoints with out-of-bounds entries set to 0
        """
        keypoints = keypoints.clone()
        
        x = keypoints[..., 0]
        y = keypoints[..., 1]

        in_bounds = (x >= 0) & (x < width) & (y >= 0) & (y < height)

        # Broadcast to last dimension and zero out (x, y, conf) for invalid keypoints
        keypoints[~in_bounds] = 0.0

        return keypoints
    