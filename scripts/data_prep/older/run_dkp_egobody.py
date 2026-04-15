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

from pipeline.vitpose import ViTPose
from pipeline.dense2d import DKPModel
from pipeline.vitpose.imutils import boxes_2_cs, crop_pad_resize, keypoints_to_bbox
from pipeline.utils import compute_xyxy_bbox_torch, video2frames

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

    # vitpose & DKP
    vitpose = ViTPose(size='huge', pretrain=True).cuda()
    model_dkp = DKPModel('data/pretrain/encdec_Cond-ViT-Large-verts_595', device='cuda')

    # Egobody
    release_data_root = f'{DATA_BASE_PATH}/egobody'
    anns = sorted(glob(f'{release_data_root}/labels/*.pt'))
    print('Running DKP on Egobody ...')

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

        betas_out = smplxs[gender](global_orient = orient* 0,
                                    body_pose = pose* 0,
                                    betas = betas,
                                    transl = transl * 0,
                                    left_hand_pose = lh* 0,
                                    right_hand_pose = rh * 0,
                                    jaw_pose = torch.zeros_like(orient),
                                    leye_pose = torch.zeros_like(orient),
                                    reye_pose = torch.zeros_like(orient),
                                    expression = torch.zeros([len(orient), 10]).cuda()
                                    )
        betas_verts = betas_out.vertices.cpu()
        height = (betas_verts[:, :, 1].max(dim=1)[0] - 
                betas_verts[:, :, 1].min(dim=1)[0])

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

        # --- Dataloader for ViTPose
        dsvit = vitpose.get_inference_dataset(imgfiles, bboxes)
        dlvit = DataLoader(dsvit, batch_size=64, shuffle=False, num_workers=16)

        # --- Run ViTPose
        keypoints = []
        for batch in dlvit:
            crops, centers, scales = batch
            _, _, pred = vitpose.forward(crops.cuda(), 
                                centers.cuda(), 
                                scales.cuda()
                                )
            keypoints.extend(pred)

        keypoints = torch.stack(keypoints, dim=0)

        # --- Dataloader for DKP
        dkp_ds = model_dkp.get_inference_dataset(imgfiles, bboxes, keypoints)
        dkp_dl = DataLoader(dkp_ds, batch_size=16, num_workers=16, shuffle=False)

        # --- Run DKP
        dkp_list = []
        for batch in dkp_dl:
            ptimg, centers, scales, kpts = batch
            dkp = model_dkp.forward(ptimg.cuda(), centers, scales, kpts.cuda())
            dkp_list.append(dkp)

        dkp = np.concatenate(dkp_list, axis=0)
        dkp = torch.from_numpy(dkp)

        # --- Save LOD files
        lod_file = anns[k]
        proc_data = torch.load(lod_file)
        proc_data['height'] = height
        proc_data['vitpose'] = keypoints
        proc_data['lo6d_mesh2d'] = dkp

        torch.save(proc_data, lod_file)

    return

if __name__ == "__main__":
    tyro.cli(main)