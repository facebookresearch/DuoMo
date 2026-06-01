# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import time
import json
import warnings
import logging
from logging import Logger
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from src.utils.rotation_conversions import matrix_to_rotation_6d

from omegaconf import OmegaConf
from ..data.camera_motion import compute_camera_motion
from ..processors.gvhmr_camera import CameraAugmentorV11
from .model_factory import create_model
from .. utils import distrib as dist
from ..utils.eval_utils import mesh_fft
from ..utils.enums import FeatName
from ..utils.system_paths import (
    CHECKPOINT_DIR,
    LO6D_FULL_BODY_PARTS_PATH, 
    LO6D_STATS_PATH,
    LO6D_JOINT_PATH,
    SMPLX_MODEL_DIR,
)

from .converter import get_lod2smplx
from smplx import SMPLXLayer as SMPLX


class BaseProcessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("device_dummy", torch.zeros(0))

    def device(self):
        return self.device_dummy.device

    def save(self, filename: str):
        torch.save(self.state_dict(), f"{filename}_tmp")
        os.rename(f"{filename}_tmp", filename)  # make saving atomic

    def load(self, filename: str):
        self.load_state_dict(torch.load(filename, weights_only=True), assign=True)
        # ## DEBUG !!!!!
        # ## NEED TO REMOVE
        # pp = torch.load(filename, weights_only=True)
        # keys = [k for k in pp]
        # for k in keys:
        #     if 'preprocessors.1' in k:
        #         _ = pp.pop(k)

        # self.load_state_dict(pp, assign=True, strict=False)

    def estimate_or_load(
        self,
        data_matrix_fn: Callable,
        filename: str,
        n: int = 100_000,
        stats_on_sequence: bool = False,
        stats_len: int = 50,
    ):
        if n == 0:
            return

        while not os.path.exists(filename):
            if dist.is_main_process():
                data_matrix = data_matrix_fn(
                    n=n, stats_on_sequence=stats_on_sequence, stats_len=stats_len
                )
                self.estimate(data_matrix)
                self.save(filename)
            else:
                time.sleep(5)

        self.load(filename)

    def forward(self, data: Dict[str, torch.Tensor], inverse: bool = False):
        if inverse:
            return self._unapply_preprocessor(data)
        else:
            return self._apply_preprocessor(data)

    def estimate(self, data: Dict[str, torch.Tensor]):
        """
        template for the preprocessor learning/estimation method
        Args:
            data: {feat_name: ... x D tensor} dictionary of ... x D tensors containing
                the features to normalize along the last dimension
        Returns: None
        """
        raise NotImplementedError()

    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):
        """
        Apply the preprocessor to the data
        Args:
            data: {feat_name: ... x D tensor} dictionary of ... x D tensors containing
                the features to normalize along the last dimension
        Returns:
            {feat_name: ... x D tensor} dictionary of ... x D tensors containing the
                normalized features (note that keys may have been added or removed)
        """
        raise NotImplementedError()

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        """
        Apply the preprocessor to the data
        Args:
            data: {feat_name: ... x D tensor} dictionary of ... x D tensors containing
                the features to normalize along the last dimension
        Returns:
            {feat_name: ... x D tensor} dictionary of ... x D tensors containing the
                normalized features (note that keys may have been added or removed)
        """
        raise NotImplementedError()


class PreprocessorChain(BaseProcessor):
    def __init__(
        self,
        *preprocessors,  # can be nothing, then preprocessor chain will just do nothing
    ):
        super().__init__()
        self.preprocessors = nn.ModuleList(preprocessors)

    def estimate(self, data: Dict[str, torch.Tensor]):
        if data is None:
            return
        
        data = {k: v.clone() for k, v in data.items()}
        for preprocessor in self.preprocessors:
            preprocessor.estimate(data)
            data = preprocessor._apply_preprocessor(data)

    @torch.no_grad()
    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):
        for preprocessor in self.preprocessors:
            data = preprocessor._apply_preprocessor(data)
        return data

    @torch.no_grad()
    def _unapply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        for preprocessor in reversed(self.preprocessors):
            data = preprocessor._unapply_preprocessor(data)
        return data
    
    def remove_augmentations(self,):
        augmentations = [AugDropPart]
        preprocessors = self.preprocessors
        preprocessors = nn.ModuleList([p for p in preprocessors 
                                       if not isinstance(p, tuple(augmentations))])
        self.preprocessors = preprocessors
        return


class GenCamMotion(BaseProcessor):
    def __init__(self, ds_list=['chatsy']):
        super().__init__()
        self.ds_list = ds_list
        self.lod2joints = torch.load(LO6D_JOINT_PATH).to_dense()
        self.lod2joints = torch.concat([self.lod2joints[[12]], 
                                        self.lod2joints])
        self.wham_cam_augmentor = CameraAugmentorV11()

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):
        ds = data.get('dataset')
        if ds is None:
            return data

        bn = len(data['dataset'])
        valid = torch.zeros([bn]).bool()
        for i, dn in enumerate(data['dataset']):
            if dn in self.ds_list:
                valid[i] = True
        
        if valid.sum() <= 0:
            return data
        
        if valid.sum() > 0:
            v3d = data[FeatName.LO6D_MESH.v][valid]
            j3d = self.lod2joints @ v3d.cpu()

            cam_ext = []
            for b in range(len(j3d)):
                T_w2c = self.wham_cam_augmentor(j3d[b])
                cam_ext.append(T_w2c)
            
            cam_ext = torch.stack(cam_ext)[..., :3, :4]
            cam_motion = compute_camera_motion(cam_ext)

            data['cam_ext'][valid] = cam_ext.to(v3d)
            data['cam_motion'][valid] = cam_motion.to(v3d)
        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data


class CamTranformMeshes(BaseProcessor):
    def __init__(self):
        super().__init__()

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):
        if data.get('world2cam') is None:
            return data
        
        world2cam = data['world2cam'].bool()
        if world2cam.sum() > 0:
            device = self.device()
            v3d = data[FeatName.LO6D_MESH.v].to(device)
            Rcw = data[FeatName.CAM_EXT.v][..., :3, :3].to(device)
            tcw = data[FeatName.CAM_EXT.v][..., :3, -1:].to(device)
            v3d = v3d @ Rcw.mT + tcw.mT

            data[FeatName.LO6D_MESH.v][world2cam] = v3d[world2cam]

        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data


class WorldTransformMeshes(BaseProcessor):
    def __init__(self):
        super().__init__()

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):
        if data.get('lo6d_mesh') is None or data.get('cam_motion') is None:
            return data
        
        cam_motion = data['cam_motion']
        R_1c = cam_motion[...,:3,:3]
        t_1c = cam_motion[...,:3,-1:]

        vc = data['lo6d_mesh']
        vw = vc @ R_1c.mT + t_1c.mT
        data['lo6d_mesh_1'] = vw

        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):

        return data


class DetectFootContact(BaseProcessor):
    def __init__(self):
        super().__init__()
        body_parts = json.load(open(LO6D_FULL_BODY_PARTS_PATH))
        self.left_foot = body_parts['foot_left_set']
        self.right_foot = body_parts['foot_right_set']
        self.vel_thr = 0.15   # 0.15 m/s

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):

        # before z-score normalization
        if 'lo6d_mesh_1' in data:
            vw = data['lo6d_mesh_1']
            l_foot = vw[:, :, self.left_foot]
            r_foot = vw[:, :, self.right_foot]

            l_vel = (l_foot[:,1:] - l_foot[:,:-1]).pow(2).sum(-1).sqrt() / 0.033
            r_vel = (r_foot[:,1:] - r_foot[:,:-1]).pow(2).sum(-1).sqrt() / 0.033

            l_contact = l_vel < self.vel_thr
            r_contact = r_vel < self.vel_thr
            data['left_foot_contact'] = l_contact
            data['right_foot_contact'] = r_contact

        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):

        return data
    

class AugDropPart(BaseProcessor):
    def __init__(self, augmentation=0.8, not_use_aug=[], segment_masking=True):
        super().__init__()
        self.part_idx = json.load(open(LO6D_FULL_BODY_PARTS_PATH, 'r'))
        self.is_train = True
        self.aug_prob = augmentation
        self.not_use_aug = not_use_aug
        self.segment_masking = segment_masking

        # Need to update parts !!!
        self.valid_parts = ['head', 'torso', 
                            'hands', 'left_hand', 'right_hand',
                            'upper_body', 'upper_left', 'upper_right',
                            'lower_body', 'lower_left', 'lower_right',
                            'feet', ] 

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):
        # lo6d_mesh2d torch.Size([32, 200, 595, 2]) or ([200, 595, 2])
        if self.is_train is False:

            return data
        
        if data.get('lo6d_mesh') is None:
            return data

        v2d = data[FeatName.LO6D_MESH2D.v]
        valid = data['valid']

        if v2d.dim() == 4: # [B, T, V, 3]
            for i in range(len(v2d)):
                ds = data['dataset'][i]
                if ds in self.not_use_aug:
                    v2d[i] = self.apply_augmentation(v2d[i], valid[i], 0.05)
                else:
                    v2d[i] = self.apply_augmentation(v2d[i], valid[i])

        elif v2d.dim() == 3:  # [T, V, 3]
            v2d = self.apply_augmentation(v2d, valid)
        else:
            raise ValueError(f"Unsupported input shape: {v2d.shape}")

        data[FeatName.LO6D_MESH2D.v] = v2d
        return data

    def apply_augmentation(self, v, valid, aug_prob=None):
        if aug_prob is None:
            aug_prob = self.aug_prob

        # v: [T, J, 3] 
        if torch.rand(1) < aug_prob:
            v = self.apply_mask_augmentation(v, valid)

        if torch.rand(1) < aug_prob:
            v = self.apply_noise_augmentation(v)

        if torch.rand(1) < aug_prob:
            v = self.apply_perturb_augmentation(v)
        
        return v

    def apply_mask_augmentation(self, v, valid):
        # If v2d is already naturally occluded, skip masking augmentation
        if valid.sum() > 0:
            v_valid =  v[valid.bool()]
        else:
            v_valid = v
        vis = v_valid[..., [-1]]
        invis_per_t = (vis < 1e-6).sum((-1,-2))
        invis_max = invis_per_t.max(dim=0).values
        if invis_max > 80:  # naturally occluded
            vis = v[:, :, [-1]]
            v = v * vis
            return v

        # otherwise, apply mask augmentation
        v = v.clone()
        ## mask a segment
        if torch.rand(1) < 0.1: #and self.segment_masking:
            v = self.random_mask_segment(v)
        ## mask parts
        else:
            parts = np.random.choice(self.valid_parts, 
                                    np.random.choice([1,2]))
            for part in parts:
                v = self.random_mask_part(v, part)

        return v

    def apply_noise_augmentation(self, v):
        v = v.clone()
        parts = np.random.choice(self.valid_parts, 
                                 np.random.choice([1,2]))

        for part in parts:
            v = self.random_noise_part(v, part)

        return v

    def apply_perturb_augmentation(self, v):
        v = v.clone()
        parts = np.random.choice(self.valid_parts, 
                                 np.random.choice([1,2]))

        for part in parts:
            v = self.random_perturb_part(v, part)

        return v

    def random_mask_segment(self, v):
        duration = np.random.randint(
                0.025 * len(v), 
                0.2 * len(v)
                )
        start = np.random.randint(0, len(v)-duration+1)
        v[start : start+duration, :] = 0
        return v

    def random_mask_part(self, v, part):
        idx = self.part_idx[part]

        # How much part
        if torch.rand(1) < 0.1:
            idx = idx  # the whole part
        else:
            sample = np.random.randint(
                0.1 * len(idx), 
                1.0 * len(idx)
                )
            idx = np.random.permutation(idx)[:sample]
        
        # How much time
        if torch.rand(1) < 0.1:
            v[:, idx] = 0 # the whole duration
        else:
            duration = np.random.randint(
                    0.1 * len(v), 
                    1.0 * len(v)
                    )
            start = np.random.randint(0, len(v)-duration+1)
            v[start : start+duration, idx] = 0
                        
        return v

    def random_noise_part(self, v, part):
        idx = self.part_idx[part]

        # Gaussian noise
        points = v
        min_xy = points.amin(dim=1)  # [T, 2]
        max_xy = points.amax(dim=1)  # [T, 2]
        bbox_size = (max_xy - min_xy).max(dim=1).values  # [T], max of width and height

        noise_std = np.random.uniform(0.005, 0.015)
        std_per_frame = noise_std * bbox_size  # [T]
        std_per_point = std_per_frame[:, None, None]  # [T, 1, 1]
        noise = torch.randn_like(points) * std_per_point  # [T, V, 2]
        
        # How much part
        if torch.rand(1) < 0.1:
            idx = idx  # the whole part
        else:
            sample = np.random.randint(
                0.1 * len(idx), 
                1.0 * len(idx)
                )
            idx = np.random.permutation(idx)[:sample]
        
        # How much time
        if torch.rand(1) < 0.5:
            duration = np.random.randint(
                    0.1 * len(v), 
                    1.0 * len(v)
                    )
            start = np.random.randint(0, len(v)-duration+1)
            v[start : start+duration, idx, :2] += noise[start : start+duration, idx, :2]
        else:
            duration = np.random.randint(
                    0.1 * len(v), 
                    0.5 * len(v) # we should increase this to 1.0
                    )
            start = np.random.randint(0, len(v)-duration+1)
            v[start : start+duration, idx, :2] += noise[[0], idx, :2]
                            
        return v

    def random_perturb_part(self, v, part):
        idx = self.part_idx[part]

        # Gaussian noise
        points = v
        min_xy = points.amin(dim=1)  # [T, 2]
        max_xy = points.amax(dim=1)  # [T, 2]
        bbox_size = (max_xy - min_xy).max(dim=1).values  # [T], max of width and height

        noise_std = np.random.uniform(0.01, 0.06) # good lower bound
        std_per_frame = noise_std * bbox_size  # [T]
        std_per_point = std_per_frame[:, None, None]  # [T, 1, 1]
        noise = torch.randn_like(points) * std_per_point  # [T, V, 2]

        # How much time
        duration = np.random.randint(
                0.01 * len(v), 
                0.50 * len(v)
                )
        start = np.random.randint(0, len(v)-duration+1)
        
        # How to perturb
        ### 1. Random shuffle
        if torch.rand(1) < 0.25:  
            # How much part
            sample = np.random.randint(
                0.1 * len(idx), 
                0.8 * len(idx)
                )
            idx = np.random.permutation(idx)[:sample]

            # Random shuffle
            shuffle = np.random.permutation(idx)
            v[start : start+duration, idx] = v[start : start+duration, shuffle]

        ### 2. Random shift
        else:
            # How much part
            if torch.rand(1) < 0.1:
                idx = idx  # the whole part
            else:
                sample = np.random.randint(
                    0.1 * len(idx), 
                    1.0 * len(idx)
                    )
                idx = np.random.permutation(idx)[:sample]

            # Random shift
            if torch.rand(1) < 0.5:
                v[start : start+duration, idx, :2] += noise[start : start+duration, [0], :2]
            else:
                v[start : start+duration, idx, :2] += noise[[0], [0], :2]
     
        return v
    

    def drop_part(self, v):
        v = v.clone()

        ########## PART MASKING ##########
        r = torch.rand(1)
        rr = torch.rand(1)
        idx = []
        # No drop
        if r < 0.2:
            idx = []
        # Drop hands
        elif r < 0.4:
            if rr < 0.33:
                idx = self.part_idx['hands']
            elif rr < 0.66:
                idx = self.part_idx['left_hand']
            else:
                idx = self.part_idx['right_hand']
        # Drop arms
        elif r < 0.6:
            if rr < 0.33:
                idx = self.part_idx['upper_body']
            elif rr < 0.66:
                idx = self.part_idx['upper_left']
            else:
                idx = self.part_idx['upper_right']
        # Drop legs
        else:
            if rr < 0.33:
                idx = self.part_idx['lower_body']
            elif rr < 0.66:
                idx = self.part_idx['lower_left']
            else:
                idx = self.part_idx['lower_right']


        ########## NOISE MODELING ##########
        r = torch.rand(1)
        # Drop points
        if r < 0.10:
            # drop 50~200 point, consistent across frames
            vnum = v.shape[-2]
            drop = torch.randint(50, 200, [1])
            idx = idx + torch.randperm(vnum)[:drop].tolist()
        elif r < 0.20:  
            # drop 0~100 point, different across frame
            v = self.vectorized_random_point_dropout(v, max_drop=100)

        # Noise points
        elif r < 0.4:
            v = self.vectorized_random_point_addnoise(v, max_drop=100, noise_std=0.01)
        elif r < 0.6:
            v = self.vectorized_random_point_addnoise(v, max_drop=200, noise_std=0.001)

        ########## For demo testing ##########
        # v = self.vectorized_random_point_addnoise(v, max_drop=100, noise_std=0.01)
        # idx = self.part_idx['lower_body']
        ######################################

        v[..., idx, :] = 0
        
        return v

    @staticmethod
    def vectorized_random_point_dropout(points, max_drop=100):
        """
        Args:
            points: Tensor of shape [T, J, 2]
            max_drop: Maximum number of points to drop per frame
        Returns:
            points_dropped: Tensor with some 2D points zeroed out per frame
        """
        T, J, D = points.shape
        device = points.device

        # Random number of points to drop for each frame [T]
        num_drop = torch.randint(0, max_drop + 1, (T,), device=device)

        # Generate random scores [T, J] and compute top-k masks
        rand_scores = torch.rand((T, J), device=device)  # higher = more likely to keep

        # For each frame, find a threshold that keeps (J - num_drop) largest
        # Pad to ensure gather works for all T
        topk = J - num_drop
        topk_clamped = torch.clamp(topk, min=1)  # avoid topk=0, which is invalid
        values, _ = torch.topk(rand_scores, topk_clamped.max().item(), dim=1)

        # Get threshold for each row
        row_thresh = values[torch.arange(T), topk_clamped - 1]  # [T]

        # Build keep mask: keep those >= threshold (drop the rest)
        keep_mask = rand_scores >= row_thresh.unsqueeze(1)  # [T, J]
        keep_mask = keep_mask.unsqueeze(-1)  # [T, J, 1]

        return points * keep_mask


    @staticmethod
    def vectorized_random_point_addnoise(points, max_drop=100, noise_std=0.02):
        """
        Args:
            points: Tensor of shape [T, J, 2/3]
            max_drop: Maximum number of points to drop per frame
        Returns:
            points_dropped: Tensor with some 2D points zeroed out per frame
        """
        T, J, D = points.shape
        device = points.device

        # Random number of points to drop for each frame [T]
        num_drop = torch.randint(0, max_drop + 1, (T,), device=device)

        # Generate random scores [T, J] and compute top-k masks
        rand_scores = torch.rand((T, J), device=device)  # higher = more likely to keep

        # For each frame, find a threshold that keeps (J - num_drop) largest
        # Pad to ensure gather works for all T
        topk = J - num_drop
        topk_clamped = torch.clamp(topk, min=1)  # avoid topk=0, which is invalid
        values, _ = torch.topk(rand_scores, topk_clamped.max().item(), dim=1)

        # Get threshold for each row
        row_thresh = values[torch.arange(T), topk_clamped - 1]  # [T]

        # Build keep mask: keep those >= threshold (drop the rest)
        keep_mask = rand_scores >= row_thresh.unsqueeze(1)  # [T, J]
        keep_mask = keep_mask.unsqueeze(-1)  # [T, J, 1]

        # Add noise
        min_xy = points.amin(dim=1)  # [T, 2]
        max_xy = points.amax(dim=1)  # [T, 2]
        bbox_size = (max_xy - min_xy).max(dim=1).values  # [T], max of width and height

        std_per_frame = noise_std * bbox_size  # [T]
        std_per_point = std_per_frame[:, None, None]  # [T, 1, 1]

        noise = torch.randn_like(points) * std_per_point  # [T, V, 2]
        noise_mask = ~ keep_mask

        points[..., :2] = (points + noise * noise_mask)[..., :2]
    
        return points


    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data


class AugDropHeight(BaseProcessor):
    def __init__(self, ):
        super().__init__()

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        height = data.get('body_height', None)
        if height is not None:
            height = height.clone()
            drop = torch.rand(len(height)) < 0.5
            height[drop] = 0.0
            data['body_height'] = height

        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data


class AugDropFrames(BaseProcessor):
    def __init__(self, aug_prob=0.5, max_len=0.80):
        super().__init__()
        self.aug_prob = aug_prob
        self.max_len = max_len

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        
        valid_frame = data.get('valid_frame')

        # during testing
        if valid_frame is not None:
            return data
        
        # during training
        valid_frame = data['valid'].clone()

        for v in valid_frame:
            if torch.rand(1) < self.aug_prob:
                duration = np.random.randint(
                        0.025 * len(v), 
                        self.max_len * len(v)
                        )
                start = np.random.randint(0, len(v)-duration+1)
                v[start : start+duration] = 0
            
        data['valid_frame'] = valid_frame

        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data


class ProjectMeshes(BaseProcessor):
    def __init__(self, not_use_proj=[]):
        super().__init__()
        self.not_use_proj = not_use_proj

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):
        if data.get('lo6d_mesh') is None:
            return data
        
        device = self.device()

        # Project lo6d_mesh
        K = data[FeatName.CAM_K.v].to(device)
        vc = data[FeatName.LO6D_MESH.v].to(device)  
        v2d = vc @ K.transpose(-1,-2)
        v2d = (v2d/(v2d[...,[-1]]+1e-6))[...,:2]

        # Not using projection: BEDLAM (using DKP output instead)
        use_proj = [d not in self.not_use_proj for d in data['dataset']]
        lo6d_mesh2d = data['lo6d_mesh2d']
        lo6d_mesh2d[use_proj] = v2d[use_proj]
        v2d = lo6d_mesh2d

        # determine visibility 
        bound = data.get(FeatName.IMAGE_BOUND.v, None)
        vis = self.get_visibility_mask(v2d, bound)

        # fallback: too invisible -> set to all visible
        # (at least one frame has 100 points visible)
        # (protect training stability)
        min_visible = 100
        vis_per_t = vis.sum([-2,-1]) # [B, T]
        max_per_b = vis_per_t.max(dim=1).values
        fallback_mask = (max_per_b < min_visible)
        if fallback_mask.any():
            vis[fallback_mask] = 1.0

        # [x, y, vis] (zero-out the invalid part)
        v2d = torch.cat([v2d, vis], dim=-1)
        valid = data['valid'].bool()
        v2d[~valid] = 0

        data[FeatName.LO6D_MESH2D.v] = v2d

        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data

    @staticmethod
    def get_visibility_mask(points: torch.Tensor, img_bound: torch.Tensor) -> torch.Tensor:
        """
        Determine whether each 2D point is within the image bound.

        Args:
            points: Tensor of shape [B, T, J, 2] - 2D points.
            img_bound: Tensor of shape [B, 4] - [xmin, ymin, xmax, ymax] per batch.

        Returns:
            visibility: Tensor of shape [B, T, J, 1] with 1.0 if in-bound, 0.0 otherwise.
        """
        if img_bound is None:
            visibility = torch.ones_like(points)
            return visibility[..., [-1]]

        B, T, J, _ = points.shape

        # Reshape image bounds for broadcasting: [B, 1, 1, 4]
        bound = img_bound[:, None, None, :]  # [B, 1, 1, 4]
        xmin, ymin, xmax, ymax = bound[..., 0], bound[..., 1], bound[..., 2], bound[..., 3]

        # Split coordinates
        x, y = points[..., 0], points[..., 1]

        # Check whether each point is within bound
        in_bound = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)  # [B, T, J]

        # Convert to float and add trailing dimension for shape [B, T, J, 1]
        visibility = in_bound.unsqueeze(-1).float()

        return visibility


class CenterMeshes(BaseProcessor):
    def __init__(self, ):
        super().__init__()
        lod2joints = torch.load(LO6D_JOINT_PATH).to_dense()
        self.register_buffer('lod2joints', lod2joints)
        self.root_idx = 12

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        if data.get('lo6d_mesh') is None:
            return data
        
        meshes = data[FeatName.LO6D_MESH.v]
        joints = torch.einsum('kv, btvi-> btki', self.lod2joints, meshes)
        root = joints[..., [self.root_idx], :]

        data[FeatName.LO6D_MESH.v] = meshes - root
        data['lo6d_transl'] = root
        return data

    def _unapply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        if data.get('lo6d_mesh') is None:
            return data
        
        root  = data.get('lo6d_transl')
        data[FeatName.LO6D_MESH.v] = data[FeatName.LO6D_MESH.v] + root

        return data
    

class FlattenMeshes(BaseProcessor):
    def __init__(self):
        super().__init__()
        self.valid_features = [
            FeatName.MESH.v,
            FeatName.SPARSE_MESH.v,
            f"{FeatName.SPARSE_MESH.v}_{FeatName.CANONICAL.v}",
            FeatName.REFERENCE_BODY.v,
            FeatName.LO6D_MESH.v,
            FeatName.LO6D_MESH2D.v,
            f"{FeatName.LO6D_MESH.v}_{FeatName.CANONICAL.v}",
            'lo6d_transl',
        ]

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):
        for valid_features in self.valid_features:
            if valid_features in data:
                data[valid_features] = data[valid_features].flatten(-2, -1)
        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        for valid_features in self.valid_features:
            if valid_features in data:
                if valid_features == FeatName.LO6D_MESH2D.v:
                    data[valid_features] = data[valid_features].unflatten(-1, (-1, 1))
                else:
                    data[valid_features] = data[valid_features].unflatten(-1, (-1, 3))
        return data
        

class LOD6GlobalNormalizer(BaseProcessor):
    def __init__(self, ):
        super().__init__()
        lod6_stats = torch.load(LO6D_STATS_PATH)
        self.lod6_mean = lod6_stats['global_mean_center']
        self.lod6_std = lod6_stats['global_std_center']
        self.transl_mean = lod6_stats['root_mean']
        self.transl_std = lod6_stats['root_std']

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        
        if data.get('lo6d_mesh') is None:
            return data

        meshes = data[FeatName.LO6D_MESH.v]
        data[FeatName.LO6D_MESH.v] = (meshes - self.lod6_mean.to(meshes)) / self.lod6_std.to(meshes)

        transl = data['lo6d_transl']
        data['lo6d_transl'] = (transl - self.transl_mean.to(meshes)) / self.transl_std.to(meshes)
        
        return data

    def _unapply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        
        if data.get('lo6d_mesh') is None:
            return data
        
        meshes = data[FeatName.LO6D_MESH.v]
        data[FeatName.LO6D_MESH.v] = (meshes * self.lod6_std.to(meshes)) + self.lod6_mean.to(meshes)

        transl = data.get('lo6d_transl', None)
        if transl is not None:
            data['lo6d_transl'] = (transl * self.transl_std.to(meshes)) + self.transl_mean.to(meshes)
            
        return data
    

class MMD_lift(BaseProcessor):
    def __init__(self, model_dir=f'{CHECKPOINT_DIR}/duomo_cam'):
        super().__init__()
        cfg_path = f'{model_dir}/config.yaml'
        cfg = OmegaConf.load(cfg_path)
        logger = self.get_dummy_logger()

        model = create_model(cfg, logger=logger)
        ckptf = f'{model_dir}/checkpoint.pt'
        ckpt = torch.load(ckptf, weights_only=False)
        msg = model.load_state_dict(ckpt['model_state_dict'], strict=False)

        for param in model.parameters():
            param.requires_grad = False

        self.model = model
        self.prep = PreprocessorChain(
            CenterMeshes(),
            LOD6GlobalNormalizer(),
            FlattenMeshes(),
        )
        self.smooth = True
        self.steps = 50

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass
    
    @torch.no_grad()
    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        batch = data
        n_batch, T = data['lo6d_mesh2d'].shape[:2]
        
        # Camera-space motion ddim
        model_inputs = self.model.model.prepare_cond(batch, T)
        sample = self.model.ddim(
                    shape=(n_batch,T,595*3+3), 
                    steps=self.steps, cfg_weight=0,
                    zero_noise=True,
                    **model_inputs,   
                )

        sample = {'lo6d_mesh': sample[..., :-3],
                 'lo6d_transl': sample[..., -3:]}
        sample = self.prep(sample, inverse=True)
        pred = sample['lo6d_mesh']

        # World-space lifting
        cam_motion = batch['cam_motion']
        R_1c = cam_motion[...,:3,:3]
        t_1c = cam_motion[...,:3,-1:]
        vw = pred @ R_1c.mT + t_1c.mT
        
        data['lo6d_mesh_cam'] = pred
        data['lo6d_mesh_lift']  = vw
        
        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data

    def get_dummy_logger(self, name=None):
        logger = logging.getLogger(name)
        logger.handlers = []  # Remove any existing handlers
        logger.propagate = False
        logger.addHandler(logging.NullHandler())
        return logger
    

class AugSmooth(BaseProcessor):
    def __init__(self, aug_prob=0.5):
        super().__init__()
        self.aug_prob = aug_prob

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        
        if data.get('lo6d_mesh') is None:
            return data

        pred = data['lo6d_mesh_lift'] # [B, T, V, 3]
    
        for i in range(len(pred)):
            if torch.rand(1) < self.aug_prob:
                # from 0.1 to 0.3
                cutoff_ratio = 0.1 + (0.3 - 0.1) * torch.rand(1).item()
                pred[[i]] = mesh_fft(pred[[i]], 
                                     cutoff_ratio=cutoff_ratio)

        data['lo6d_mesh_lift'] = pred
 
        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data


class AugWorldMotion(BaseProcessor):
    def __init__(self, aug_prob=0.5):
        super().__init__()
        self.aug_prob = aug_prob

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        
        if data.get('lo6d_mesh') is None:
            return data

        pred = data['lo6d_mesh_lift'] # [B, T, V, 3]
        
        for i in range(len(pred)):
            prob = torch.rand(1)
            if prob < 0.25:
                pred[[i]] = self.jitter_motion(pred[[i]])
            elif prob < 0.50:
                pred[[i]] = self.smooth_motion(pred[[i]])
            
        data['lo6d_mesh_lift'] = pred
 
        return data

    def smooth_motion(self, pred):
        cutoff_ratio = 0.1 + (0.3 - 0.1) * torch.rand(1).item()
        pred = mesh_fft(pred, cutoff_ratio=cutoff_ratio)
        return pred
    
    def jitter_motion(self, pred):
        # only jitter the root trajectory
        B, T = pred.shape[:2]
        noise_level = 0.01 + (0.05 - 0.01) * torch.rand(1).item()
        jitter = torch.randn([B, T, 1, 3]) * noise_level
        pred = pred + jitter.to(pred)
        return pred

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data


class To_SMPLX(BaseProcessor):
    def __init__(self, ):
        super().__init__()
        self.lod2smplx = get_lod2smplx()
        for param in self.lod2smplx.parameters():
            param.requires_grad = False

        self.smplx = SMPLX(SMPLX_MODEL_DIR)
        self.lod2joints = torch.load(LO6D_JOINT_PATH).to_dense().cuda()


    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    @torch.no_grad()
    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        if 'lo6d_mesh_1' in data:
            meshes = data['lo6d_mesh_1']
            B, T = meshes.shape[:2]

            meshes = meshes.view(B*T, -1, 3)
            pred_v3d, pred_j3d, smplx_params = self.convert_smpl(meshes)
            pred_v3d = pred_v3d.view(B, T, -1, 3)
            pred_j3d = pred_j3d.view(B, T, -1, 3)

            global_orient = smplx_params[0].view(B, T, 1, 3, 3)
            body_pose = smplx_params[1].view(B, T, -1, 3, 3)
            betas = smplx_params[2].view(B, T, 10)
            trans = smplx_params[3].view(B, T, 3)

            vel = trans[..., 1:, :] - trans[..., :-1, :]
            vel = torch.cat([torch.zeros_like(vel[:,[0]]), vel], dim=1)

            global_orient = matrix_to_rotation_6d(global_orient)
            body_pose = matrix_to_rotation_6d(body_pose)

            global_orient = global_orient.reshape(B, T, -1)
            body_pose = body_pose.reshape(B, T, -1)

            data['smpl_v3d_1'] = pred_v3d
            data['smpl_j3d_1'] = pred_j3d

            data['smpl_glob_1'] = global_orient
            data['smpl_pose_1'] = body_pose
            data['smpl_betas_1'] = betas
            data['smpl_vel_1'] = vel
            data['smpl_trans_1'] = trans

        if 'lo6d_mesh_lift' in data:
            meshes = data['lo6d_mesh_lift']
            B, T = meshes.shape[:2]

            meshes = meshes.view(B*T, -1, 3)
            smplx_params = self.convert_smpl_fast(meshes)

            global_orient = smplx_params[0].view(B, T, 1, 3, 3)
            body_pose = smplx_params[1].view(B, T, -1, 3, 3)
            betas = smplx_params[2].view(B, T, 10)
            trans = smplx_params[3].view(B, T, 3)

            vel = trans[..., 1:, :] - trans[..., :-1, :]
            vel = torch.cat([torch.zeros_like(vel[:,[0]]), vel], dim=1)

            global_orient = matrix_to_rotation_6d(global_orient)
            body_pose = matrix_to_rotation_6d(body_pose)

            global_orient = global_orient.reshape(B, T, -1)
            body_pose = body_pose.reshape(B, T, -1)

            data['smpl_glob_lift'] = global_orient
            data['smpl_pose_lift'] = body_pose
            data['smpl_betas_lift'] = betas
            data['smpl_vel_lift'] = vel
            data['smpl_trans_lift'] = trans

        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        return data

    def convert_smpl(self, pred_lod): 
        # move lod to origin for better conversion
        rw = self.lod2joints @ pred_lod
        rw = rw[:,[12]]
        pred_lod = pred_lod - rw

        # trained converter
        pred_smplx = self.lod2smplx(pred_lod, inference=True)
        grot, pose, betas, trans, _, _ = pred_smplx

        # return vertices and joints
        smplx_out = self.smplx(global_orient = grot.cuda(),
                                body_pose = pose.cuda(),
                                betas = betas.cuda())
        pred_v3d = smplx_out.vertices
        pred_j3d = smplx_out.joints[..., :24, :3]
        trans += rw[:,0,:]

        return pred_v3d, pred_j3d, [grot, pose, betas, trans]

    def convert_smpl_fast(self, pred_lod): 
        # move lod to origin for better conversion
        rw = self.lod2joints @ pred_lod
        rw = rw[:,[12]]
        pred_lod = pred_lod - rw

        # trained converter
        pred_smplx = self.lod2smplx(pred_lod, inference=True)
        grot, pose, betas, trans, _, _ = pred_smplx
        trans += rw[:,0,:]

        return [grot, pose, betas, trans]


class WorldCenterMeshes(BaseProcessor):
    def __init__(self, ):
        super().__init__()
        lod2joints = torch.load(LO6D_JOINT_PATH).to_dense()
        self.register_buffer('lod2joints', lod2joints)
        self.root_idx = 12

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        if 'lo6d_mesh_1' in data:
            meshes = data['lo6d_mesh_1']
            joints = torch.einsum('kv, btvi-> btki', self.lod2joints, meshes)
            root = joints[..., [self.root_idx], :]

            vel = root[..., 1:, :, :] - root[..., :-1, :, :]
            vel = torch.cat([torch.zeros_like(vel[:,[0]]), vel], dim=1)

            data['lo6d_mesh_1'] = meshes - root
            data['lo6d_vel_1'] = vel
            data['lo6d_root_1'] = root

        if 'lo6d_mesh_lift' in data:
            meshes = data['lo6d_mesh_lift']
            joints = torch.einsum('kv, btvi-> btki', self.lod2joints, meshes)
            root = joints[..., [self.root_idx], :]

            vel = root[..., 1:, :, :] - root[..., :-1, :, :]
            vel = torch.cat([torch.zeros_like(vel[:,[0]]), vel], dim=1)

            data['lo6d_mesh_lift'] = meshes - root
            data['lo6d_vel_lift'] = vel
            data['lo6d_root_lift'] = root

        return data

    def _unapply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        if 'lo6d_mesh_1' in data:
            vel = data['lo6d_vel_1']
            meshes = data['lo6d_mesh_1']
            init_pos = data['lo6d_root_1'][:, [0]]

            if 'valid_frame' in data:
                init_pos = []
                valid = data['valid_frame']
                root = data['lo6d_root_1']
                displacements = torch.cumsum(vel, dim=1)

                for v, r, d in zip(valid, root, displacements):
                    first = v.argmax().item()  # first nonzero
                    first_root = r[[first]] - d[[first]]
                    init_pos.append(first_root)

                init_pos = torch.stack(init_pos)
            
            displacements = torch.cumsum(vel, dim=1)
            root = init_pos + displacements
            data['lo6d_mesh_1'] = meshes + root
            data['lo6d_root_1'] = root

        if 'lo6d_mesh_lift' in data:
            vel = data['lo6d_vel_lift']
            meshes = data['lo6d_mesh_lift']
            init_pos = data['lo6d_root_lift'][:, [0]]
            
            displacements = torch.cumsum(vel, dim=1)
            root = init_pos + displacements
            data['lo6d_mesh_lift'] = meshes + root

        return data


class LOD6WorldNormalizer(BaseProcessor):
    def __init__(self, vel_std = 0.01):
        super().__init__()
        lod6_stats = torch.load(LO6D_STATS_PATH)
        self.lod6_mean = lod6_stats['global_mean_center']
        self.lod6_std = lod6_stats['global_std_center']
        self.vel_mean = torch.zeros([3])
        self.vel_std = torch.ones([3]) * vel_std


    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        if 'lo6d_mesh_1' in data:
            meshes = data['lo6d_mesh_1']
            data['lo6d_mesh_1'] = (meshes - self.lod6_mean.to(meshes)) / self.lod6_std.to(meshes)

            vel = data['lo6d_vel_1']
            data['lo6d_vel_1'] = (vel - self.vel_mean.to(meshes)) / self.vel_std.to(meshes)

        if 'lo6d_mesh_lift' in data:
            meshes = data['lo6d_mesh_lift']
            data['lo6d_mesh_lift'] = (meshes - self.lod6_mean.to(meshes)) / self.lod6_std.to(meshes)

            vel = data['lo6d_vel_lift']
            data['lo6d_vel_lift'] = (vel - self.vel_mean.to(meshes)) / self.vel_std.to(meshes)
        
        if 'smpl_vel_1' in data:
            vel = data['smpl_vel_1']
            data['smpl_vel_1'] = (vel - self.vel_mean.to(vel)) / self.vel_std.to(vel)

        if 'smpl_vel_lift' in data:
            vel = data['smpl_vel_lift']
            data['smpl_vel_lift'] = (vel - self.vel_mean.to(vel)) / self.vel_std.to(vel)
        
        return data

    def _unapply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        
        if 'lo6d_mesh_1' in data:
            meshes = data['lo6d_mesh_1']
            data['lo6d_mesh_1'] = (meshes * self.lod6_std.to(meshes)) + self.lod6_mean.to(meshes)

            vel = data['lo6d_vel_1']
            data['lo6d_vel_1'] = (vel * self.vel_std.to(meshes)) + self.vel_mean.to(meshes)

        if 'lo6d_mesh_lift' in data:
            meshes = data['lo6d_mesh_lift']
            data['lo6d_mesh_lift'] = (meshes * self.lod6_std.to(meshes)) + self.lod6_mean.to(meshes)

            vel = data['lo6d_vel_lift']
            data['lo6d_vel_lift'] = (vel * self.vel_std.to(meshes)) + self.vel_mean.to(meshes)

        if 'smpl_vel_1' in data:
            vel = data['smpl_vel_1']
            data['smpl_vel_1'] = (vel * self.vel_std.to(vel)) + self.vel_mean.to(vel)

        if 'smpl_vel_lift' in data:
            vel = data['smpl_vel_lift']
            data['smpl_vel_lift'] = (vel * self.vel_std.to(vel)) + self.vel_mean.to(vel)
            
        return data


class WorldFlattenMeshes(BaseProcessor):
    def __init__(self):
        super().__init__()
        self.valid_features = [
            'lo6d_mesh_1',
            'lo6d_vel_1',
            'lo6d_mesh_lift',
            'lo6d_vel_lift',
        ]

    def estimate(self, data: Dict[str, torch.Tensor]):
        pass

    def _apply_preprocessor(self, data: Dict[str, torch.Tensor]):
        for valid_features in self.valid_features:
            if valid_features in data:
                data[valid_features] = data[valid_features].flatten(-2, -1)
        return data

    def _unapply_preprocessor(self, data: Dict[str, torch.Tensor]):
        for valid_features in self.valid_features:
            if valid_features in data:
                if valid_features == FeatName.LO6D_MESH2D.v:
                    data[valid_features] = data[valid_features].unflatten(-1, (-1, 1))
                else:
                    data[valid_features] = data[valid_features].unflatten(-1, (-1, 3))
        return data
    

class ZScoreNormalizer(BaseProcessor):
    def __init__(
        self,
        features: Tuple[str] = (FeatName.TRANS.v,),
        collapse: bool = False,
    ):
        super().__init__()
        self.features = features
        self.collapse = collapse

        for feat_name in features:
            self.register_buffer(f"mean_{feat_name}", torch.zeros(1))
            self.register_buffer(f"std_{feat_name}", torch.ones(1))

        # dimensionality of mean and std buffers is determined by checkpoint,
        # so we need a pre-hook before loading a state dict to resize the buffers
        # accordingly, else pytorch raises a size mismatch exception
        self._register_load_state_dict_pre_hook(self._state_dict_loader_hook)

    def _state_dict_loader_hook(self, state_dict, prefix, *args) -> None:
        for feat_name in self.features:
            self.__setattr__(
                f"mean_{feat_name}", state_dict[f"{prefix}mean_{feat_name}"]
            )
            self.__setattr__(f"std_{feat_name}", state_dict[f"{prefix}std_{feat_name}"])

    def estimate(self, data: Dict[str, torch.Tensor]):
        for feat_name in self.features:
            data_matrix = data[feat_name]
            if self.collapse:
                # compute normalization on all dimensions
                self.__setattr__(f"mean_{feat_name}", data_matrix.mean())
                self.__setattr__(f"std_{feat_name}", data_matrix.std())
            else:
                # compute normalization of all except last dimension
                dims = tuple(range(len(data_matrix.shape[:-1])))
                self.__setattr__(f"mean_{feat_name}", data_matrix.mean(dim=dims))
                self.__setattr__(f"std_{feat_name}", data_matrix.std(dim=dims))
            self.__setattr__(
                f"std_{feat_name}",
                torch.clamp(self.__getattr__(f"std_{feat_name}"), min=1e-8),
            )

    def _apply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        for feat_name in self.features:
            data[feat_name] = (
                data[feat_name] - self.__getattr__(f"mean_{feat_name}")
            ) / self.__getattr__(f"std_{feat_name}")
        return data

    def _unapply_preprocessor(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        for feat_name in self.features:
            if feat_name not in data:
                # NOTE: sometimes it does not exist if we are doing partial dictionary
                return data

            data[feat_name] = data[feat_name] * self.__getattr__(
                f"std_{feat_name}"
            ) + self.__getattr__(f"mean_{feat_name}")
        return data