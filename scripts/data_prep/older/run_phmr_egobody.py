import os
import sys
import cv2
import joblib
import tyro
import numpy as np
import contextlib
import torch
from tqdm import tqdm
from glob import glob
from torch.amp import autocast
from torch.utils.data import Dataset, DataLoader
from pytorch3d.transforms import axis_angle_to_matrix 

sys.path.append('.')
sys.path.append('src')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import smplx
from src.utils.system_paths import DATA_BASE_PATH
from src.data.bedlan_feat_dataloader import BedlamDataset, get_T_w2c_from_wcparams, mid2featname

from torch.amp import autocast
from pipeline.prompt_hmr import load_model_from_folder, InferenceDataset
from pipeline.prompt_hmr.models.inference import prepare_batch
from pipeline.utils import compute_xyxy_bbox_torch
from pipeline.vitpose.imutils import boxes_2_cs, crop_pad_resize, keypoints_to_bbox

with contextlib.redirect_stdout(None):
    smplx2lod6 = joblib.load(SMPLX2LOD).to_dense().cuda()

smplxs = {g : smplx.create(
            SMPLX_MODEL_DIR.replace('/smplx',''), 
            model_type='smplx', gender=g,
            use_pca=True, num_pca_comps=12,  
            flat_hand_mean=False, 
            ).cuda()
            for g in ['neutral', 'male', 'female']}

def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor


def main(s: int = None, 
         e: int = None):

    # PHMR
    phmr = load_model_from_folder('data/pretrain/phmr')

    # Egobody
    release_data_root = f'{DATA_BASE_PATH}/egobody'
    anns = sorted(glob(f'{release_data_root}/labels/*.pt'))
    print('Running PHMR on Egobody ...')

    for k in tqdm(range(len(anns))):

        proc_data = torch.load(anns[k])
        imgnames = proc_data['imgnames']
        imgfiles = [f'{release_data_root}/{name}' for name in imgnames]

        gender = proc_data['gender']
        cam_k = proc_data['cam_int'].cuda()
        T_m2c = proc_data['T_m2c'].cuda()

        orient = proc_data['orient'].cuda()
        pose = proc_data['pose'].cuda()
        betas = proc_data['betas'].cuda()
        transl = proc_data['transl'].cuda()
        lh = proc_data['left_hand_pca'].cuda()
        rh = proc_data['right_hand_pca'].cuda()

        smplx_out = smplxs[gender](global_orient = orient,
                                    body_pose = pose,
                                    betas = betas,
                                    transl = transl,
                                    left_hand_pose = lh,
                                    right_hand_pose = rh,
                                    jaw_pose = torch.zeros_like(orient),
                                    leye_pose = torch.zeros_like(orient),
                                    reye_pose = torch.zeros_like(orient),
                                    expression = torch.zeros([len(orient), 10]).cuda()
                                    )
        vm = smplx_out.vertices
        vm = smplx2lod6 @ vm

        R = T_m2c[...,:3,:3]
        T = T_m2c[...,:3,-1:]
        vc = vm @ R.mT + T.mT
        v2d = vc @ cam_k.mT
        v2d = v2d[...,:2] / v2d[...,-1:]
        v2d = v2d.cpu()

        # bboxes
        img = cv2.imread(imgfiles[0])
        bboxes = torch.stack([compute_xyxy_bbox_torch(p2d, img.shape[:2], 1.1) for p2d in v2d])
        cam_int = cam_k.cpu()

        # --- Make Dataloader
        phmr_ds = InferenceDataset(imgfiles, bboxes, cam_int)
        phmr_dl = DataLoader(phmr_ds, batch_size=64, shuffle=False, collate_fn=lambda x: x)

        # --- Run PHMR
        all_features = []
        for inputs in phmr_dl:
            with autocast('cuda'):
                batch = prepare_batch(inputs, img_size=896, interaction=False)
                output = phmr.extract_features(batch)
                features = torch.cat([f['features'] for f in output])
                all_features.append(features)

        all_features = torch.cat(all_features, dim=0).cpu()

        # --- Save LOD files
        lod_file = anns[k]
        proc_data = torch.load(lod_file)
        proc_data['features'] = all_features

        torch.save(proc_data, lod_file)

    return

if __name__ == "__main__":
    tyro.cli(main)