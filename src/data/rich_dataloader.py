# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import joblib
from glob import glob
from torch.utils.data import Dataset
from src.utils.rotation_conversions import axis_angle_to_matrix
from smplx import SMPLLayer as SMPL
from smplx import SMPLXLayer as SMPLX
from ..utils.system_paths import DATA_BASE_PATH, SMPL_MODEL_DIR, SMPLX_MODEL_DIR, SMPLX2SMPL


def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

class RICHDataset(Dataset):
    """
    Rich Dataset Class 
    """

    def __init__(self, ann_path, data_dir):
        super(RICHDataset, self).__init__()
        self.data_file = ann_path
        self.data_dir = data_dir
        self.smpl = SMPL(SMPL_MODEL_DIR, gender='neutral')
        self.smplxs = {g:SMPLX(SMPLX_MODEL_DIR, gender=g) for g in ['neutral', 'male', 'female']}
        self.smplx2smpl = torch.tensor(joblib.load(SMPLX2SMPL)['matrix']).float()

        # Grab necessary data
        self.anns = torch.load(ann_path, weights_only=False)
        self.seqs = [k for k in self.anns]
        self.seqnames = [seq.replace('/', '-') for seq in self.seqs]
        self.lodfiles = [f'{data_dir}/{name}.pt' for name in self.seqnames]
     

    def __len__(self, ):
        return len(self.seqs)
    
    def __getitem__(self, index):
        return self.get_sequence(index)

    def get_sequence(self, index):
        seq = self.seqs[index]
        seqdata = self.anns[seq]
        lodfile = self.lodfiles[index]
        loddata = torch.load(lodfile)

        frame_id = seqdata['frame_id']    
        seqlen = len(frame_id)        
        # imgfiles = sorted(glob(f'{DATA_BASE_PATH}/rich/{seq}/*.jpeg'))
        # imgfiles = [imgfiles[i] for i in frame_id]

        # Camera extrinsic
        cam_ext = loddata['cam_ext']
        R = cam_ext[...,:3, :3]
        T = cam_ext[...,:3, -1:]

        # SMPLX data (labeled in world/multiview space)
        gender = seqdata['gender']
        smplx_params = seqdata['gt_smplx_params']

        global_orient = smplx_params['global_orient'].unflatten(-1,(-1,3))
        body_pose = smplx_params['body_pose'].unflatten(-1,(-1,3))
        betas = smplx_params['betas']
        transl = smplx_params['transl']

        global_orient = axis_angle_to_matrix(global_orient)
        body_pose = axis_angle_to_matrix(body_pose)

        smplx_out = self.smplxs[gender](global_orient=global_orient, body_pose=body_pose,
                                        betas=betas, transl=transl)
        smplx_verts = smplx_out.vertices
        smpl_verts = self.smplx2smpl @ smplx_verts
        smpl_joints = self.smpl.J_regressor @ smpl_verts

        smpl_verts = smpl_verts @ R.mT + T.mT
        smpl_joints = smpl_joints @ R.mT + T.mT
        
        # LOD data
        lo6d_mesh2d = loddata['lo6d_mesh2d']
        imgfeat = loddata['features']
        height = loddata['height'].mean()
        cam_int = loddata['cam_k'].expand(seqlen, -1, -1)
        cam_ext = loddata['cam_ext'].expand(seqlen, -1, -1)
        cam_motion = self.compute_camera_motion(cam_ext)
        pred_cam_motion = cam_motion.clone()
        valid = torch.ones([seqlen]).long()
        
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
    