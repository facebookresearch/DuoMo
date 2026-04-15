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
from src.data.emdb_dataloader import EMDBDataset

from pipeline.prompt_hmr import load_model_from_folder, InferenceDataset
from pipeline.prompt_hmr.models.inference import prepare_batch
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

    phmr = load_model_from_folder('data/pretrain/phmr')
    feat_dict = {}
    
    # ---- EMDB 1
    ann_path = f"{DATA_BASE_PATH}/emdb/emdb1_lod_labels.npz"
    feat_dir = f"{DATA_BASE_PATH}/GVHMR/EMDB/hmr4d_support"
    ds = EMDBDataset(ann_path, feat_dir)
    seqs = [k for k in ds.seq_mapper]
    for i, seq in enumerate(tqdm(seqs)):
        sidx, eidx = ds.seq_mapper[seq]
        imgnames = ds.imgnames[sidx : eidx]
        seqdata = ds.get_sequence(i, gt_2d=False)

        cam_int = seqdata['cam_k']
        vc = seqdata['smpl_verts']
        v2d = vc @ cam_int.mT
        v2d = v2d[...,:2] / v2d[...,-1:]

        imgfiles = [f'{DATA_BASE_PATH}/emdb/{im}' for im in imgnames]
        img = cv2.imread(imgfiles[0])
        bboxes = torch.stack([compute_xyxy_bbox_torch(p2d, img.shape[:2]) for p2d in v2d])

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

        # --- Record seq features
        seqname = seq.replace('/', '_')
        feat_dict[seqname] = {'features': all_features}

    # ---- EMDB 2
    ann_path = f"{DATA_BASE_PATH}/emdb/emdb2_lod_labels.npz"
    feat_dir = f"{DATA_BASE_PATH}/GVHMR/EMDB/hmr4d_support"
    ds = EMDBDataset(ann_path, feat_dir)
    seqs = [k for k in ds.seq_mapper]
    for i, seq in enumerate(tqdm(seqs)):
        sidx, eidx = ds.seq_mapper[seq]
        imgnames = ds.imgnames[sidx : eidx]
        seqdata = ds.get_sequence(i, gt_2d=False)

        cam_int = seqdata['cam_k']
        vc = seqdata['smpl_verts']
        v2d = vc @ cam_int.mT
        v2d = v2d[...,:2] / v2d[...,-1:]

        imgfiles = [f'{DATA_BASE_PATH}/emdb/{im}' for im in imgnames]
        img = cv2.imread(imgfiles[0])
        bboxes = torch.stack([compute_xyxy_bbox_torch(p2d, img.shape[:2]) for p2d in v2d])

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

        # --- Record seq features
        seqname = seq.replace('/', '_')
        feat_dict[seqname] = {'features': all_features}
    

    # ---- Save as one file
    phmr_file = f'{ds.feat_dir}/emdb_phmr.pt'
    torch.save(feat_dict, phmr_file)


    return

if __name__ == "__main__":
    tyro.cli(main)