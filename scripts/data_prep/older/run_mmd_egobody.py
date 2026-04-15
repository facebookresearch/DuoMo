import os
import sys 
import cv2
import joblib
import torch
import tyro
import numpy as np
from glob import glob
from tqdm import tqdm
import contextlib
import matplotlib.pyplot as plt
from smplx import SMPLLayer as SMPL
from smplx import SMPLXLayer as SMPLX

sys.path.append('.')
sys.path.append('src')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from src.utils.system_paths import DATA_BASE_PATH, LO6D_JOINT_PATH
from src.data.emdb_dataloader import EMDBDataset
from src.utils.io import save_ply, format_and_move_data
from src.vis.renderer import Renderer
from src.vis.visualizer import draw_2d_meshv2
from src.vis.traj import fit_floor_height
from src.data.camera_motion import compute_camera_motion
from models.mm_diffusion import Mesh_Motion_Diffusion
from utils.eval_utils import *

lod2joints = torch.load(LO6D_JOINT_PATH).to_dense().cuda()
lod_mesh = joblib.load('src/assets/lod6.pkl')
faces = lod_mesh['faces']


with contextlib.redirect_stdout(None):
    smplx2smpl = torch.tensor(joblib.load(SMPLX2SMPL)['matrix']).float().cuda()
    smplx = SMPLX(SMPLX_MODEL_DIR).cuda()
    smpl  = SMPL(SMPL_MODEL_DIR).cuda()
    smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g).cuda() for g in ['neutral', 'male', 'female']}
    smplx2lod6 = joblib.load(SMPLX2LOD).to_dense().cuda()


def main():

    # WorldMMD
    model_dir = '/home/yufuwang/experiments/mmd_13'
    ckpt_file = f'{model_dir}/cuda0/checkpoints/best.pt'
    mmd = Mesh_Motion_Diffusion(model_dir, ckpt_file)

    # Egobody
    release_data_root = f'{DATA_BASE_PATH}/egobody'
    anns = sorted(glob(f'{release_data_root}/labels/*.pt'))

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

        thresh = 3  # 3~15 
        conf = lo6d_mesh2d[:, :, -1] > thresh
        lo6d_mesh2d[~conf] = 0
        lo6d_mesh2d[~valid_frame] = 0

        # --- Inputs
        batch = {'cam_k': seqdata['cam_int'],
                'cam_motion': cam_motion,
                'lo6d_mesh2d': lo6d_mesh2d,
                'imgfeat': seqdata['features'],
                'body_height': seqdata['height'].mean(),
                'valid_frame': seqdata['valid']}

        for k, v in batch.items():
            batch[k] = v.unsqueeze(0)

        batch = format_and_move_data(batch, device='cuda', dtype=torch.float32)

        # --- Prediction
        results, sample = mmd.reconstruct_motion(batch, steps=200, include_smpl=False, 
                                                guidance_scale=[0.8, 0.0],
                                                guidance_stop=50)
        # results = mmd.gravity_align(imgfiles[0], results)

        # --- Egobody-specific Scene Space
        cam_motion = results['cam_motion']
        pred_lod6_lift = results['pred_lod6_lift']
        pred_lod6_world = results['pred_lod6_world']

        T_wm = seqdata['T_m2w']
        T_cm = seqdata['T_m2c']
        T_wc = T_wm @ T_cm.inverse()
        R, t = T_wc[[0],:3,:3], T_wc[[0],:3,3:]

        results['cam_motion'] = T_wc
        results['pred_lod6_lift'] = pred_lod6_lift @ R.mT + t.mT
        results['pred_lod6_world'] = pred_lod6_world @ R.mT + t.mT

        # # --- For special floor visualization
        # offset = fit_floor_height(results['pred_lod6_world'], 'lowest', 'y')
        # results['cam_motion'][:,:3,-1] -= offset
        # results['pred_lod6_lift']      -= offset
        # results['pred_lod6_world']     -= offset

        # --- Save results
        folder = 'results/egobody_results'
        os.makedirs(folder, exist_ok=True)

        results['imgnames'] = imgnames
        results['scene'] = scene
        torch.save(results, f'{folder}/{i:02d}_{scene}.pt')


    return

if __name__ == "__main__":
    tyro.cli(main)