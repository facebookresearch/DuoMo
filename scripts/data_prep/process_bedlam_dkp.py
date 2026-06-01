# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import cv2
import torch
import joblib
import numpy as np
from glob import glob
from tqdm import tqdm
from torch.utils.data import DataLoader
from smplx import SMPLLayer as SMPL
from smplx import SMPLXLayer as SMPLX
from src.utils.system_paths import DATA_BASE_PATH, SMPLX_MODEL_DIR, SMPLX_TO_LO6D, LO6D_MESH

lod_dict = joblib.load(LO6D_MESH)
smplx = SMPLX(SMPLX_MODEL_DIR).cuda()
smplxs = {g:SMPLX(SMPLX_MODEL_DIR, gender=g, num_pca_comps=12).cuda() for g in ['neutral', 'male', 'female']}
smplx2lod6 = joblib.load(SMPLX_TO_LO6D).to_dense().cuda()


""" GVHMR functions """
current_dir = os.path.dirname(os.path.abspath(__file__))
gvhmr_path = os.path.join(current_dir, "../../third_party/GVHMR") 
sys.path.insert(0, gvhmr_path)
from hmr4d.utils.geo.hmr_global import get_tgtcoord_rootparam, get_T_w2c_from_wcparams, get_c_rootparam, get_R_c2gv


""" BEDLAM DKP """
from configs import paths
from src.models.dense2d import DKPModel
from src.processors.vitpose import ViTPose
from src.data.bedlan_dataloader import BedlamDataset

def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

def compute_xyxy_bbox_torch(points: torch.Tensor, image_shape: tuple, scale: float = 1.0) -> torch.Tensor:
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points should be of shape (N, 2)")

    x_min = torch.min(points[:, 0])
    y_min = torch.min(points[:, 1])
    x_max = torch.max(points[:, 0])
    y_max = torch.max(points[:, 1])

    # Compute center and size
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    bw = (x_max - x_min) * scale
    bh = (y_max - y_min) * scale

    # Recalculate corners
    x_min = cx - bw / 2
    y_min = cy - bh / 2
    x_max = cx + bw / 2
    y_max = cy + bh / 2

    h, w = image_shape
    dtype = points.dtype
    device = points.device

    x_min = torch.clamp(x_min, 0, w - 1)
    y_min = torch.clamp(y_min, 0, h - 1)
    x_max = torch.clamp(x_max, 0, w - 1)
    y_max = torch.clamp(y_max, 0, h - 1)

    return torch.tensor([x_min, y_min, x_max, y_max], dtype=dtype, device=device)

# vitpose & DKP
vitpose = ViTPose(paths.VITPOSE_PATH).cuda()
model_dkp = DKPModel(paths.DENSE_KPT_DIR, device='cuda')

root = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/hmr4d_support'
data_dir = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/labels_lod6'
ds = BedlamDataset(root, data_dir, seq_len=120)
mids = ds.idx2meta

for mid in tqdm(mids):
    seqname = '_'.join(mid.split('/')[3:])
    data = ds.motion_files[mid].copy()
    cam_k = data['cam_int']

    proc_data = torch.load(f'{ds.data_dir}/{seqname}.pt')
    vw = proc_data['lod_verts']
    cam_ext = proc_data['T_w2c']

    R_cw = cam_ext[...,:3,:3]
    t_cw = cam_ext[...,:3,-1:]
    vc = vw @ R_cw.mT + t_cw.mT
    v2d = vc @ cam_k.mT
    v2d = v2d[..., :2] / v2d[..., -1:]
    v2d = v2d.cpu()

    scene = mid.split('/')[3]
    seqnum = mid.split('/')[5].split('.')[0]
    imgdir = f'{DATA_BASE_PATH}/bedlam/images/{scene}/jpg/{seqnum}'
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
        heatmaps  = vitpose(crops.cuda())
        kpts = vitpose.keypoints_from_heatmaps(heatmaps, centers, scales)
        keypoints.extend(kpts)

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
    lod_file = f'{ds.data_dir}/{seqname}.pt'
    proc_data = torch.load(lod_file)
    proc_data['vitpose'] = keypoints
    proc_data['lo6d_mesh2d'] = dkp

    torch.save(proc_data, lod_file)