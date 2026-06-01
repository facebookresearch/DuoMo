# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import torch
import joblib
import numpy as np
from time import time
from tqdm import tqdm
import warnings
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from pathlib import Path

from .processors.video_utils import est_video_camk
from .processors.spec import est_video_gravity
from .processors.tracker import Tracker
from .processors.vitpose import ViTPose
from .processors.phmr import PHMREncoder

from .data.camera_motion import compute_camera_motion
from .models.dense2d import DKPModel
from .models.duomo_diffusion import Mesh_Motion_Diffusion
from .utils.io import format_and_move_data
from .utils.system_paths import LO6D_MESH
from configs import paths


def run_cam_est(video_path, cam_param=None):
    cam_param = cam_param or {}
    cam_gravity = est_video_gravity(video_path, paths.SPEC_PATH)

    # 1. Build the default estimations
    camera = {
        'cam_int': est_video_camk(video_path),
        'cam_ext': None,
        'pitch': cam_gravity['pitch'],
        'roll': cam_gravity['roll'],
    }

    # 2. Overwrite with any valid user-provided params (e.g., cam_int, cam_ext)
    for key in ['cam_int', 'cam_ext']:
        if key in cam_param:
            camera[key] = cam_param[key]

    return camera

def run_detection(video_path):
    tracker = Tracker(paths.YOLO_PATH)
    boxes = tracker.track_main_person(video_path)
    return boxes

def run_vitpose(video_path, boxes):
    vitpose = ViTPose(paths.VITPOSE_PATH).cuda()
    dsvit = vitpose.get_inference_dataset(video_path, boxes)
    dlvit = DataLoader(dsvit, batch_size=64, shuffle=False, num_workers=4)

    keypoints = []
    for batch in tqdm(dlvit, desc='Sparse keypoint detection'):
        images, centers, scales = batch
        heatmaps  = vitpose(images.cuda())
        kpts = vitpose.keypoints_from_heatmaps(heatmaps, centers, scales)
        keypoints.extend(kpts)

    keypoints = torch.stack(keypoints, dim=0)
    return keypoints

def run_dense_kpts(video_path, boxes, keypoints):
    model_dkp = DKPModel(paths.DENSE_KPT_DIR, device='cuda')
    dkp_ds = model_dkp.get_inference_dataset(video_path, boxes, keypoints)
    dkp_dl = DataLoader(dkp_ds, batch_size=16, shuffle=False, num_workers=4)

    dkp_list = []
    for batch in tqdm(dkp_dl, desc='Dense keypoint detection'):
        ptimg, centers, scales, kpts = batch
        dkp = model_dkp.forward(ptimg.cuda(), centers, scales, kpts.cuda())
        dkp_list.append(dkp)

    dkp = np.concatenate(dkp_list, axis=0)
    dkp = torch.from_numpy(dkp)
    return dkp

def run_imgfeat(video_path, boxes, cam_int):
    phmr_encoder = PHMREncoder(paths.PHMR_DIR)
    phmr_ds = phmr_encoder.get_inference_dataset(video_path, boxes, cam_int)
    phmr_dl = DataLoader(phmr_ds, batch_size=64, shuffle=False, collate_fn=lambda x: x)

    imgfeat = []
    for inputs in tqdm(phmr_dl, desc='Image features'):
        with torch.amp.autocast('cuda'):
            features = phmr_encoder(inputs)
            imgfeat.append(features)

    imgfeat = torch.cat(imgfeat, dim=0).cpu()
    return imgfeat

def load_or_compute(filepath, compute_func, *args, **kwargs):
    """
    Checks if a file exists. 
    If yes: Loads and returns it.
    If no: Runs the compute function, saves result, and returns it.
    """
    if os.path.exists(filepath):
        print(f"[INFO] Loading cached result: {filepath}")
        return torch.load(filepath)
    
    print(f"[INFO] Computing and saving to: {filepath}")
    result = compute_func(*args, **kwargs)
    torch.save(result, filepath)
    return result

def run_preprocess(video_path: str, output_dir: str, cam_param: dict=None):
    cam_file = f'{output_dir}/camera.pt'
    box_file = f'{output_dir}/boxes.pt'
    kpt_file = f'{output_dir}/kpts.pt'
    dkp_file = f'{output_dir}/dense_kpts.pt'
    imgfeat_file = f'{output_dir}/imgfeat.pt'

    camera = load_or_compute(cam_file, run_cam_est, video_path=video_path, cam_param=cam_param)
    boxes = load_or_compute(box_file, run_detection, video_path=video_path)
    kpts = load_or_compute(kpt_file, run_vitpose, video_path=video_path, boxes=boxes)
    dkp = load_or_compute(dkp_file, run_dense_kpts, video_path=video_path, boxes=boxes, keypoints=kpts)
    imgfeat = load_or_compute(imgfeat_file, run_imgfeat, video_path=video_path, boxes=boxes, cam_int=camera['cam_int'])
    return camera, dkp, imgfeat


class MotionDiffusionPipeline():
    def __init__(self, cfg):
        self.cfg = OmegaConf.load(cfg)
        self.mmd = None
        return
    
    def __call__(self, video_path: str, cam_param: dict=None, boxes: torch.Tensor=None, render_output: bool=True):
        root = Path(__file__).parent.parent
        vidname = os.path.basename(video_path)
        output_dir = f"{root}/results/{os.path.splitext(vidname)[0]}"
        os.makedirs(output_dir, exist_ok=True)
        
        camera, dkp, imgfeat, valid_frame = self.run_preprocess(video_path, output_dir, cam_param=cam_param, boxes=boxes)
        print(f"[INFO] Motion diffusion ...")
        results = self.run_duomo(camera, dkp, imgfeat, valid_frame, cam_gravity=True)

        print(f"[INFO] Saving to: {output_dir}/motion.pt")
        torch.save(results, f'{output_dir}/motion.pt')

        if render_output:
            from .vis.pyrenderer import render_video_overlay, render_world_space
            verts_cam = results['pred_lod6_cam'].numpy()
            verts_world = results['pred_lod6_world'].numpy()
            faces = joblib.load(LO6D_MESH)['faces']
            focal = camera['cam_int'][0,0,0]

            render_video_overlay(video_path, 
                                 output_path=f'{output_dir}/output_camera_space.mp4',
                                 verts_list=verts_cam,
                                 faces=faces,
                                 focal_length=(focal, focal)
                                 )
            
            render_world_space(output_path=f'{output_dir}/output_world_space.mp4',
                               verts_list=verts_world,
                               faces=faces)
            
        return results
    
    def run_preprocess(self, video_path: str, output_dir: str, 
                       cam_param: dict = None, 
                       boxes: torch.Tensor = None):

        cam_file = f'{output_dir}/camera.pt'
        box_file = f'{output_dir}/boxes.pt'
        kpt_file = f'{output_dir}/kpts.pt'
        dkp_file = f'{output_dir}/dense_kpts.pt'
        imgfeat_file = f'{output_dir}/imgfeat.pt'

        if boxes is None:
            boxes = load_or_compute(box_file, run_detection, video_path=video_path)
            
        camera = load_or_compute(cam_file, run_cam_est, video_path=video_path, cam_param=cam_param)
        kpts = load_or_compute(kpt_file, run_vitpose, video_path=video_path, boxes=boxes)
        dkp = load_or_compute(dkp_file, run_dense_kpts, video_path=video_path, boxes=boxes, keypoints=kpts)
        imgfeat = load_or_compute(imgfeat_file, run_imgfeat, video_path=video_path, boxes=boxes, cam_int=camera['cam_int'])

        valid_frame = (kpts[:, :, -1] > 0.5).sum(dim=-1) > 6
        
        return camera, dkp, imgfeat, valid_frame
    
    def run_duomo(self, camera, dkp, imgfeat, valid_frame, 
                  body_height=None,
                  cam_motion=None,
                  cam_gravity=False,
                  include_smpl=False):
        
        cam_int = camera.get('cam_int')
        cam_ext = camera.get('cam_ext')

        if cam_ext is not None and cam_motion is not None:
            warnings.warn(
                "Both 'cam_ext' and 'cam_motion' were provided. "
                "'cam_motion' will be ignored and recalculated from 'cam_ext'.",
                category=UserWarning,
                stacklevel=2
            )
            cam_motion = None
        
        if cam_ext is None:
            cam_ext = torch.eye(4).expand(len(dkp),-1,-1)
        
        if cam_motion is None:
            cam_motion = compute_camera_motion(cam_ext)

        if body_height is None:
            body_height = torch.tensor(-1.)

        if self.mmd is None:
            self.mmd = Mesh_Motion_Diffusion(paths.DUOMO_CAM, paths.DUOMO_WORLD)
        
        thresh = 10
        conf = dkp[..., -1] > thresh
        lo6d_mesh2d = dkp.clone()
        lo6d_mesh2d[~conf] = 0
        lo6d_mesh2d[~valid_frame] = 0

        batch = {'cam_k': cam_int,
                'cam_motion': cam_motion,
                'lo6d_mesh2d': lo6d_mesh2d,
                'imgfeat': imgfeat,
                'body_height': body_height,
                'valid_frame': valid_frame}

        for k, v in batch.items():
            batch[k] = v.unsqueeze(0)

        batch = format_and_move_data(batch, device='cuda', dtype=torch.float32)
        results = self.mmd.reconstruct_motion(batch, 
                                              steps=self.cfg.model.steps, 
                                              cs_guide_scale=self.cfg.model.cs_guidance, 
                                              ws_guide_scale=self.cfg.model.ws_guidance,
                                              include_smpl=(include_smpl or self.cfg.model.include_smpl), 
                                              cutoff_freq=0.20)

        if cam_gravity is True:
            results = self.mmd.gravity_align(results, 
                                        pitch=camera['pitch'],
                                        roll=camera['roll'],
                                        method='lowest')

        return results