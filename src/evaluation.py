# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys 
import cv2
import torch
import joblib
from tqdm import tqdm
from glob import glob
from collections import defaultdict
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))


from src.utils.system_paths import DATA_DIR, SMPLX_MODEL_DIR, SMPLX2SMPL
from src.data.emdb_dataloader import EMDBDataset
from src.data.rich_dataloader import RICHDataset
from src.data.camera_motion import compute_camera_motion
from src.utils.evaluation import *
from .inference import MotionDiffusionPipeline as Pipeline


def evaluate_emdb(split, cfg='configs/emdb.yaml'):
    feat_dir = f"{DATA_DIR}/processed/emdb_features"
    ann_path = f"{DATA_DIR}/processed/emdb_features/emdb{split}_lod_labels.npz"
    ds = EMDBDataset(ann_path=ann_path, feat_dir=feat_dir, validation_only=False, use_mask=False)

    pipe = Pipeline(cfg)
    accumulator = defaultdict(list)

    seqs = [k for k in ds.seq_mapper]
    
    for i, seq in enumerate(tqdm(seqs)):
        seqdata = ds.get_sequence(i, gt_2d=False)

        # -- Camera motion
        cam_ext = seqdata['cam_ext'].cuda()
        R_cw = cam_ext[..., :3, :3]
        t_cw = cam_ext[..., :3, -1:]
        R_wc = R_cw.mT
        t_wc = - R_cw.mT @ t_cw

        # -- GT
        valid = seqdata['valid'].reshape(-1) > 0
        gt_v3d = seqdata['smpl_verts'].cuda()
        gt_j3d = seqdata['smpl_joints'].cuda()
        gt_j3d_world = gt_j3d @ R_wc.mT + t_wc.mT
        gt_v3d_world = gt_v3d @ R_wc.mT + t_wc.mT

        gt_j3d = gt_j3d.view(-1, 24, 3)
        gt_v3d = gt_v3d.view(-1, 6890, 3)
        gt_j3d_world = gt_j3d_world.view(-1, 24, 3)
        gt_v3d_world = gt_v3d_world.view(-1, 6890, 3)

        # --- Prediction   
        camera = {'cam_int': seqdata['cam_k']}
        dkp = seqdata['lo6d_mesh2d']
        imgfeat = seqdata['imgfeat']
        valid_frame = seqdata['valid'].bool()
        cam_motion = seqdata['pred_cam_motion']
        body_height = seqdata['body_height']

        sample = pipe.run_duomo(camera, dkp, imgfeat, valid_frame, 
                                body_height=body_height,
                                cam_motion=cam_motion,
                                include_smpl=True)
        
        # -- SMPL conversion   
        pred_v3d = sample['pred_v3d_cam'].cuda()
        pred_j3d = sample['pred_j3d_cam'].cuda()
        pred_v3d_world = sample['pred_v3d_world'].cuda()
        pred_j3d_world = sample['pred_j3d_world'].cuda()

        # -- Error: camera space
        accumulator = evalutate_cam_accuracy(gt_j3d, gt_v3d, pred_j3d, pred_v3d, 
                                            valid=valid, accumulator=accumulator, 
                                            summary= i == len(seqs)-1)
        
        accumulator = evalutate_world_accuracy(gt_j3d_world, gt_v3d_world, 
                                            pred_j3d_world, pred_v3d_world, 
                                            valid=valid, accumulator=accumulator, 
                                            summary= i == len(seqs)-1)
        

def evaluate_rich(cfg='configs/rich.yaml'):
    ann_path = f'{DATA_DIR}/processed/rich_features/rich_test_labels.pt'
    data_dir = f'{DATA_DIR}/processed/rich_features/labels_lod6'
    ds = RICHDataset(ann_path, data_dir)
    
    pipe = Pipeline(cfg)
    accumulator = defaultdict(list)
    seqs = ds.seqs
    
    for i, seq in enumerate(tqdm(seqs)):
        seqdata = ds.get_sequence(i)

        # -- Camera motion
        cam_ext = seqdata['cam_ext'].cuda()
        R_cw = cam_ext[..., :3, :3]
        t_cw = cam_ext[..., :3, -1:]
        R_wc = R_cw.mT
        t_wc = - R_cw.mT @ t_cw

        # -- GT
        valid = seqdata['valid'].reshape(-1) > 0
        gt_v3d = seqdata['smpl_verts'].cuda()
        gt_j3d = seqdata['smpl_joints'].cuda()
        gt_j3d_world = gt_j3d @ R_wc.mT + t_wc.mT
        gt_v3d_world = gt_v3d @ R_wc.mT + t_wc.mT

        gt_j3d = gt_j3d.view(-1, 24, 3)
        gt_v3d = gt_v3d.view(-1, 6890, 3)
        gt_j3d_world = gt_j3d_world.view(-1, 24, 3)
        gt_v3d_world = gt_v3d_world.view(-1, 6890, 3)

        # --- Prediction   
        camera = {'cam_int': seqdata['cam_k']}
        dkp = seqdata['lo6d_mesh2d']
        imgfeat = seqdata['imgfeat']
        valid_frame = seqdata['valid'].bool()
        cam_motion = seqdata['pred_cam_motion']
        body_height = seqdata['body_height']

        sample = pipe.run_duomo(camera, dkp, imgfeat, valid_frame, 
                                body_height=body_height,
                                cam_motion=cam_motion,
                                include_smpl=True)
        
        # -- SMPL conversion   
        pred_v3d = sample['pred_v3d_cam'].cuda()
        pred_j3d = sample['pred_j3d_cam'].cuda()
        pred_v3d_world = sample['pred_v3d_world'].cuda()
        pred_j3d_world = sample['pred_j3d_world'].cuda()

        # -- Error: camera + world space
        accumulator = evalutate_cam_accuracy(gt_j3d, gt_v3d, pred_j3d, pred_v3d, 
                                            valid=valid, accumulator=accumulator, 
                                            summary= i == len(seqs)-1)
        
        accumulator = evalutate_world_accuracy(gt_j3d_world, gt_v3d_world, 
                                            pred_j3d_world, pred_v3d_world, 
                                            valid=valid, accumulator=accumulator, 
                                            summary= i == len(seqs)-1)


def evaluate_egobody(cfg='configs/egobody.yaml'):
    import smplx
    smplxs = {g : smplx.create(
                SMPLX_MODEL_DIR.replace('/smplx',''), 
                model_type='smplx', gender=g,
                use_pca=True, num_pca_comps=12,  
                flat_hand_mean=False, 
                )
                for g in ['neutral', 'male', 'female']}

    release_data_root = f'{DATA_DIR}/processed/egobody_features'
    anns = sorted(glob(f'{release_data_root}/labels_lod6/*.pt'))
    accumulator = defaultdict(list)
    accumulator2 = defaultdict(list)
    
    pipe = Pipeline(cfg)

    # === Run MMD ===
    for i in tqdm(range(len(anns))):
        seq = os.path.basename(anns[i]).replace('.pt','')
        seqdata = torch.load(anns[i])
        scene = seqdata['scene_name']
        imgnames = seqdata['imgnames']
        imgfiles = [f'{release_data_root}/{name}' for name in imgnames]

        # --- Camera
        cam_k = seqdata['cam_int']
        cam_ext = seqdata['T_m2c'] # wrt main camera
        cam_motion = compute_camera_motion(cam_ext)
        valid_frame =  seqdata['valid']
        lo6d_mesh2d = seqdata['lo6d_mesh2d'].clone()

        thresh = 10  # 3~15 
        conf = lo6d_mesh2d[:, :, -1] > thresh
        lo6d_mesh2d[~conf] = 0
        lo6d_mesh2d[~valid_frame] = 0

        # --- Prediction
        camera = {'cam_int': cam_k}
        dkp = lo6d_mesh2d
        imgfeat = seqdata['features']
        valid_frame = seqdata['valid'].bool()
        body_height =  seqdata['height'].mean()

        sample = pipe.run_duomo(camera, dkp, imgfeat, valid_frame, 
                                body_height=body_height,
                                cam_motion=cam_motion,
                                include_smpl=True)
        
        pred_v3d = sample['pred_v3d_cam'].cuda()
        pred_j3d = sample['pred_j3d_cam'].cuda()
        pred_v3d_world = sample['pred_v3d_world'].cuda()
        pred_j3d_world = sample['pred_j3d_world'].cuda()
        
        # --- Ground truth
        gender = seqdata['gender']
        cam_k = seqdata['cam_int']
        T_m2c = seqdata['T_m2c']
        T_m2w = seqdata['T_m2w']

        orient = seqdata['orient']
        pose = seqdata['pose']
        betas = seqdata['betas']
        transl = seqdata['transl']
        lh = seqdata['left_hand_pca']
        rh = seqdata['right_hand_pca']

        smplx_out = smplxs[gender](global_orient = orient,
                                    body_pose = pose,
                                    betas = betas,
                                    transl = transl,
                                    left_hand_pose = lh,
                                    right_hand_pose = rh,
                                    jaw_pose = torch.zeros_like(orient),
                                    leye_pose = torch.zeros_like(orient),
                                    reye_pose = torch.zeros_like(orient),
                                    expression = torch.zeros([len(orient), 10])
                                    )
        gt_verts = smplx_out.vertices
        gt_verts = pipe.mmd.smplx2smpl @ gt_verts.cuda()
        gt_joints = pipe.mmd.j_regressor @ gt_verts

        R = T_m2w[...,:3,:3].cuda()
        T = T_m2w[...,:3,-1:].cuda()
        gt_j3d_world = gt_joints @ R.mT + T.mT
        gt_v3d_world = gt_verts @ R.mT + T.mT

        # -- Error: camera + world space    
        valid = valid_frame
        if i == len(anns)-1:
            print('Evaluation on visible segments')
        accumulator = evalutate_world_accuracy(gt_j3d_world, gt_v3d_world, 
                                            pred_j3d_world, pred_v3d_world, 
                                            valid=valid, accumulator=accumulator, 
                                            summary= i == len(anns)-1)
        
        if i == len(anns)-1:
            print('Evaluation on full trajectory (visible + occluded)')
        accumulator2 = evalutate_world_accuracy_full(gt_j3d_world, gt_v3d_world, 
                                                    pred_j3d_world, pred_v3d_world, 
                                                    valid=valid, accumulator=accumulator2, 
                                                    summary= i == len(anns)-1)