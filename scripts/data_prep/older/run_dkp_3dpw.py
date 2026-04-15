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

from smplx import SMPLLayer as SMPL
from smplx import SMPLXLayer as SMPLX
from src.utils.system_paths import DATA_BASE_PATH, SMPLX_MODEL_DIR, SMPL_MODEL_DIR, SMPLX2SMPL, SMPLX_TO_LO6D
from src.data.threedpw_dataloader import ThreedpwDataset

from pipeline.vitpose import ViTPose
from pipeline.dense2d import DKPModel
from pipeline.vitpose.imutils import boxes_2_cs, crop_pad_resize, keypoints_to_bbox
from pipeline.utils import compute_xyxy_bbox_torch


with contextlib.redirect_stdout(None):
    smplx2smpl = torch.tensor(joblib.load(SMPLX2SMPL)['matrix']).float().cuda()
    smplx = SMPLX(SMPLX_MODEL_DIR).cuda()
    smpl  = SMPL(SMPL_MODEL_DIR).cuda()
    smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g).cuda() for g in ['neutral', 'male', 'female']}
    smplx2lod6 = joblib.load(SMPLX2LOD).to_dense().cuda()


def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor


def main():

    # vitpose & DKP
    vitpose = ViTPose(size='huge', pretrain=True).cuda()
    model_dkp = DKPModel('data/pretrain/encdec_Cond-ViT-Large-verts_595', device='cuda')
    
    # ---- 3DPW
    root = f'{DATA_BASE_PATH}/GVHMR/3DPW/hmr4d_support'
    data_dir = f'{DATA_BASE_PATH}/GVHMR/3DPW/labels_lod6'
    ds = ThreedpwDataset(root, data_dir, seq_len=120)

    seqs = [s for s in ds.refit_smplx]

    for vid in tqdm(seqs):
        cam_k = ds.train_labels[vid]['K_fullimg']
        cam_ext = ds.train_labels[vid]['T_w2c']

        proc_data = torch.load(f'{ds.data_dir}/{vid}.pt')
        vc = proc_data['lod_verts_c']
        v2d = vc @ cam_k.mT
        v2d = v2d[...,:2] / v2d[...,-1:]

        # images
        imgdir = f'{DATA_BASE_PATH}/3dpw/imageFiles/{vid[:-2]}'
        imgfiles = sorted(glob(f'{imgdir}/*.jpg'))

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
        lod_file = f'{ds.data_dir}/{vid}.pt'
        proc_data = torch.load(lod_file)
        proc_data['vitpose'] = keypoints
        proc_data['lo6d_mesh2d'] = dkp

        torch.save(proc_data, lod_file)

    return

if __name__ == "__main__":
    tyro.cli(main)