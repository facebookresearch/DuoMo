# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import tyro
import torch
import numpy as np
import pickle as pkl
from glob import glob
from tqdm import tqdm
from collections import defaultdict
from smplx import SMPLLayer as SMPL
from src.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle

smpl = SMPL(model_path='data/body_models/smpl')
smpls = {g:SMPL('data/body_models/smpl', gender=g) for g in ['neutral', 'male', 'female']}

def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

def main(dataset_dir: str):
    '''EMDB'''
    folders = []
    for p in range(10):
        folder = sorted(glob(f'{dataset_dir}/P{p}/*'))
        folders.extend(folder)

    for spl in [1, 2]:
        emdb = []
        for folder in folders:
            annfile = f'{folder}/{folder.split("/")[-2]}_{folder.split("/")[-1]}_data.pkl'
            ann = pkl.load(open(annfile, 'rb'))
            if ann[f'emdb{spl}']:
                emdb.append(folder)

        data = defaultdict(list)
        for folder in tqdm(emdb):
            annfile = f'{folder}/{folder.split("/")[-2]}_{folder.split("/")[-1]}_data.pkl'
            ann = pkl.load(open(annfile, 'rb'))
            n_frames = ann['n_frames']

            seqname = ann['name']
            p = seqname[:2]
            seq = seqname[3:]
            imgnames = [f'{p}/{seq}/images/{i:05d}.jpg' for i in range(n_frames)]

            # SMPL
            cam_ext = ann['camera']['extrinsics']  # in the forms of R_cw, t_cw
            cam_int = ann['camera']['intrinsics']
            boxes = ann['bboxes']['bboxes']
            valid = ann['good_frames_mask']

            genders =  [ann['gender']] * n_frames
            smpl_body_poses = ann["smpl"]["poses_body"]
            smpl_grots_world = ann["smpl"]["poses_root"]
            smpl_trans_world = ann['smpl']['trans']
            smpl_betas = ann['smpl']['betas']

            smpl_betas = smpl_betas[None].repeat(n_frames, axis=0)
            cam_int = cam_int[None].repeat(n_frames, axis=0)

            # Compute: smpl_grot_cam
            camr = torch.from_numpy(cam_ext[:,:3,:3])
            poses_root = torch.from_numpy(smpl_grots_world)
            poses_root = axis_angle_to_matrix(poses_root)
            poses_root = torch.einsum('bij,bjk->bik', camr, poses_root)
            poses_root = matrix_to_axis_angle(poses_root).numpy()
            smpl_grots_cam = poses_root

            # Compute: smpl_trans_cam
            betas = tt(smpl_betas)
            poses = tt(smpl_body_poses).reshape(-1, 23, 3)
            grots = tt(smpl_grots_cam).reshape(-1, 1, 3)
            poses = axis_angle_to_matrix(poses)
            grots = axis_angle_to_matrix(grots)
            out = smpls[genders[0]](body_pose=poses, global_orient=grots, betas=betas)
            pelvis = out.joints[:,0].numpy()
            smpl_trans_cam = np.einsum('bij,bj->bi', cam_ext[:,:3,:3], smpl_trans_world+pelvis) + cam_ext[:,:3,-1] - pelvis

            # to matrix
            smpl_body_poses = axis_angle_to_matrix(tt(smpl_body_poses).reshape(-1,23,3)).numpy()
            smpl_grots_cam = axis_angle_to_matrix(tt(smpl_grots_cam).reshape(-1, 1, 3)).numpy()
            smpl_grots_world = axis_angle_to_matrix(tt(smpl_grots_world).reshape(-1, 1, 3)).numpy()

            # data
            data['imgnames'].append(imgnames)
            data['genders'].append(genders)
            data['valid'].append(valid)
            data['cam_int'].append(cam_int)
            data['cam_ext'].append(cam_ext)
            data['boxes'].append(boxes)
            data['smpl_betas'].append(smpl_betas)
            data['smpl_body_poses'].append(smpl_body_poses)
            data['smpl_grots_cam'].append(smpl_grots_cam)
            data['smpl_trans_cam'].append(smpl_trans_cam)
            data['smpl_grots_world'].append(smpl_grots_world)
            data['smpl_trans_world'].append(smpl_trans_world)

        for k in data:
            data[k] = np.concatenate(data[k])

        emdb_preprocessed_file = f'data/processed/emdb_features/emdb{spl}_lod_labels.npz'
        emdb_preprocessed_labels = dict(np.load(emdb_preprocessed_file, allow_pickle=True))
        for k, v in data.items():
            emdb_preprocessed_labels[k] = v
        np.savez(emdb_preprocessed_file, **emdb_preprocessed_labels)

if __name__ == "__main__":
    tyro.cli(main)