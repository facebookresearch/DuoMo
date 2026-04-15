import os
import sys 
import joblib
import torch
import numpy as np
from glob import glob
from tqdm import tqdm
import contextlib
from collections import defaultdict
import tyro

from smplx import SMPLLayer as SMPL
from smplx import SMPLXLayer as SMPLX

sys.path.append('.')
sys.path.append('src')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# import recipes
from models.mm_diffusion import Mesh_Motion_Diffusion
from utils.io import format_and_move_data
from utils.system_paths import DATA_BASE_PATH, LO6D_JOINT_PATH, SMPL_TO_LO6D
from utils.eval_utils import *
from utils.io import format_and_move_data
from utils.eval_utils import *
from src.utils.eval_utils import *
from src.utils.evaluation import evalutate_world_accuracy, evalutate_world_accuracy_full
from pipeline.converter import get_lod2smplx
from src.data.camera_motion import compute_camera_motion
from src.data.emdb_dataloader import EMDBDataset
from src.utils.system_paths import SMPL_MODEL_DIR, SMPLX_MODEL_DIR, SMPLX2SMPL


lod2smplx = get_lod2smplx(device='cuda')
lod2joints = torch.load(LO6D_JOINT_PATH).to_dense().cuda()
lod_mesh = joblib.load('src/assets/lod6.pkl')
faces = lod_mesh['faces']

with contextlib.redirect_stdout(None):
    smplx2smpl = torch.tensor(joblib.load(SMPLX2SMPL)['matrix']).float().cuda()
    smplx = SMPLX(SMPLX_MODEL_DIR).cuda()
    smpl  = SMPL(SMPL_MODEL_DIR).cuda()
    smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g).cuda() for g in ['neutral', 'male', 'female']}

    lod_mapping = joblib.load(SMPL_TO_LO6D)
    smpl2lod = torch.sparse_coo_tensor(*lod_mapping['smpl_to_lod_595']).to_dense()
    

# -- Model and Dataset
model_dir = '/home/yufuwang/experiments/mmd_26'
ckpt_file = f'{model_dir}/cuda0/checkpoints/best.pt'
mmd = Mesh_Motion_Diffusion(model_dir, ckpt_file)

cam_dir = f"{DATA_BASE_PATH}/emdb/camera"
feat_dir = f"{DATA_BASE_PATH}/GVHMR/EMDB/hmr4d_support"
ann_path = f"{DATA_BASE_PATH}/emdb/emdb2_lod_labels.npz"
ds = EMDBDataset(ann_path=ann_path, feat_dir=feat_dir, validation_only=False, use_mask=False)

emdb_cam_file = 'data/emdb_gen_cam_trans.pt'
emdb_gen_cam = torch.load(emdb_cam_file)
print(f'Using generated cam motion: {emdb_cam_file}')

def main(motion_type: str='lift', 
         noise_level: float=0.0):
    print(f'Running on EMDB with motion_{motion_type}')
    print(f'Using Gen Camera motion: noise_level={noise_level}')

    accumulator = defaultdict(list)
    seqs = [k for k in ds.seq_mapper]
    guidance=[1.0, 0, 0]

    for i, seq in enumerate(tqdm(seqs)):
        seqdata = ds.get_sequence(i, gt_2d=False)

        # -- Sequence as one item in batch
        for k, v in seqdata.items():
            seqdata[k] = v.unsqueeze(0)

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

        # -- Now Run each Generated Estimated Camera 
        gen_cam_motion = emdb_gen_cam[seq][noise_level]

        for pred_cam_motion in gen_cam_motion:
            pred_cam_motion = pred_cam_motion[..., :3, :4]
            pred_cam_motion = pred_cam_motion.unsqueeze(0)

            # --- Prediction   
            valid_frame =  seqdata['valid'].bool().clone()
            lo6d_mesh2d = seqdata['lo6d_mesh2d'].clone()

            thresh = 10
            conf = lo6d_mesh2d[..., -1] > thresh
            lo6d_mesh2d[~conf] = 0
            lo6d_mesh2d[~valid_frame] = 0

            batch = {'cam_k': seqdata['cam_k'],
                    'cam_motion': pred_cam_motion,
                    'lo6d_mesh2d': lo6d_mesh2d,
                    'imgfeat': seqdata['imgfeat'],
                    'body_height': seqdata['body_height'],
                    'valid_frame': seqdata['valid']}
            
            batch = format_and_move_data(batch, device='cuda', dtype=torch.float32)
            sample = mmd.reconstruct_motion(batch, steps=50, include_smpl=True, 
                                            cs_guide_scale=100, 
                                            ws_guide_scale=guidance)
            
            # -- SMPL conversion   
            pred_v3d_world = sample[f'pred_v3d_{motion_type}'].cuda()
            pred_j3d_world = sample[f'pred_j3d_{motion_type}'].cuda()

            # -- Error: camera space
            accumulator = evalutate_world_accuracy(gt_j3d_world, gt_v3d_world, 
                                                    pred_j3d_world, pred_v3d_world, 
                                                    valid=valid, accumulator=accumulator, 
                                                    summary= False)

    wa_mpjpe = np.concatenate(accumulator['wa_mpjpe']).mean()
    w_mpjpe = np.concatenate(accumulator['w_mpjpe']).mean()
    rte = np.concatenate(accumulator['rte']).mean()
    jitter = np.concatenate(accumulator['jitter']).mean()
    fs = np.concatenate(accumulator['foot_slide']).mean()
    
    print(f"WA-MPJPE: {wa_mpjpe:.1f} | W-MPJPE: {w_mpjpe:.1f} | RTE: {rte:.1f} | JITTER: {jitter:.1f} | FS: {fs:.1f}")

    return


if __name__ == "__main__":
    tyro.cli(main)