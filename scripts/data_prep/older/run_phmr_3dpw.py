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
from src.utils.system_paths import DATA_BASE_PATH
from src.data.threedpw_dataloader import ThreedpwDataset

from pipeline.prompt_hmr import load_model_from_folder, InferenceDataset
from pipeline.prompt_hmr.models.inference import prepare_batch
from pipeline.utils import compute_xyxy_bbox_torch


SMPLX_MODEL_DIR = '/home/yufuwang/datasets/body_models/smplx'
SMPL_MODEL_DIR = '/home/yufuwang/datasets/body_models/smpl'
SMPLX2SMPL = '/home/yufuwang/datasets/body_models/smplx2smpl.pkl'
SMPLX2LOD = f'{DATA_BASE_PATH}/body_models/verts_595.pkl'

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

    phmr = load_model_from_folder('data/pretrain/phmr')
    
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
        bboxes = torch.stack([compute_xyxy_bbox_torch(p2d, img.shape[:2]) for p2d in v2d])
        cam_int = cam_k.expand(len(imgfiles), -1, -1)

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

        # --- Save features
        imgfeat_file = ds.f_img_folder / f"{vid}.pt"
        imgfeat_file = str(imgfeat_file).replace('imgfeats', 'phmrfeats')
        os.makedirs(os.path.dirname(imgfeat_file), exist_ok=True)

        item = {'features': all_features,
                'img_wh': (img.shape[1], img.shape[0])}

        torch.save(item, imgfeat_file)

    return

if __name__ == "__main__":
    tyro.cli(main)