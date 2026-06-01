# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
from torch.utils.data import Dataset
from src.utils.rotation_conversions import axis_angle_to_matrix
from smplx import SMPLLayer as SMPL
from ..utils.system_paths import DATA_BASE_PATH, SMPL_MODEL_DIR, SMPLX_MODEL_DIR, SMPLX2SMPL


def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

class ThreeDPWTestDataset(Dataset):
    """
    3DPW Dataset Class 
    """

    def __init__(self, ann_path, data_dir):
        super(ThreeDPWTestDataset, self).__init__()
        self.data_file = ann_path
        self.data_dir = data_dir
        self.smpl = SMPL(SMPL_MODEL_DIR, gender='neutral')
        self.smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g, num_pca_comps=12) for g in ['neutral', 'male', 'female']}

        # Grab necessary data
        self.anns = torch.load(ann_path)
        self.seqs = [k for k in self.anns]
        self.seqnames = [k for k in self.anns]
        self.lodfiles = [f'{data_dir}/{name}.pt' for name in self.seqnames]

        # 3DPW evaluation use a legacy J_regressor
        h36m_to_14 = [6, 5, 4, 1, 2, 3, 16, 15, 14, 11, 12, 13, 8, 10, 0, 7, 9][:14]
        self.j_h36m = tt(np.load(f'{DATA_BASE_PATH}/body_models/J_regressor_h36m.npy'))
        self.j_lsp14 = self.j_h36m[h36m_to_14]
     

    def __len__(self, ):
        return len(self.seqs)
    
    def __getitem__(self, index):
        return self.get_sequence(index)

    def get_sequence(self, index):
        seq = self.seqs[index]
        seqdata = self.anns[seq]
        lodfile = self.lodfiles[index]
        loddata = torch.load(lodfile)

        # Camera extrinsic
        cam_ext = loddata['cam_ext']
        R = cam_ext[...,:3, :3]
        T = cam_ext[...,:3, -1:]

        # SMPL data (labeled in world/multiview space)
        gender = seqdata['gender']
        smplx_params = seqdata['smpl_params']

        global_orient = smplx_params['global_orient'].unflatten(-1,(-1,3))
        body_pose = smplx_params['body_pose'].unflatten(-1,(-1,3))
        betas = smplx_params['betas']
        transl = smplx_params['transl']

        global_orient = axis_angle_to_matrix(global_orient)
        body_pose = axis_angle_to_matrix(body_pose)

        smpl_out = self.smpls[gender](global_orient=global_orient, body_pose=body_pose,
                                      betas=betas, transl=transl)
        smpl_verts = smpl_out.vertices
        smpl_joints = self.j_lsp14 @ smpl_verts

        smpl_verts = smpl_verts @ R.mT + T.mT
        smpl_joints = smpl_joints @ R.mT + T.mT
        
        # LOD data
        lo6d_mesh2d = loddata['lo6d_mesh2d']
        imgfeat = loddata['features']
        height = loddata['height'].mean()
        cam_int = loddata['cam_k'].expand(len(transl), -1, -1)
        cam_ext = loddata['cam_ext']
        cam_motion = self.compute_camera_motion(cam_ext)
        pred_cam_motion = cam_motion.clone()
        valid = loddata['valid'].long()
        
        item = {'imgfeat': imgfeat,
                'body_height': height,
                'smpl_verts': smpl_verts,
                'smpl_joints': smpl_joints,
                'cam_k': cam_int,
                'cam_ext': cam_ext,
                'lo6d_mesh2d': lo6d_mesh2d,
                'valid': valid,
                'cam_motion': cam_motion,
                'pred_cam_motion': pred_cam_motion}

        return item

    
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
    