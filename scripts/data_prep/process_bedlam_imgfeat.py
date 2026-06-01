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
from src.utils.rotation_conversions import axis_angle_to_matrix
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
from src.processors.phmr import PHMREncoder
from src.data.bedlan_dataloader import BedlamDataset, mid2featname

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

phmr_encoder = PHMREncoder(paths.PHMR_DIR)

root = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/hmr4d_support'
data_dir = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/labels_lod6'
image_dir = f'{DATA_BASE_PATH}/bedlam/images'
ds = BedlamDataset(root, data_dir, seq_len=120)
mids = ds.idx2meta

for mid in tqdm(mids):
    seqname = '_'.join(mid.split('/')[3:])
    data = ds.motion_files[mid].copy()

    # --- Start-end
    range1, range2 = ds.mid_to_valid_range[mid]  # [range1, range2)
    mlength = range2 - range1
    min_motion_len = ds.min_motion_frames
    max_motion_len = ds.max_motion_frames

    start = range1
    length = mlength
    end = start + length

    # --- Load data
    body_pose = data['pose'][:,3:].reshape(-1,21,3)
    betas = data['beta'].expand(len(body_pose), -1)
    global_orient_w = data["pose"][:, :3]  
    transl_w = data["trans"]  
    global_orient_c = data["global_orient_incam"] 
    transl_c = data["trans_incam"] + data["cam_ext"][:, :3, 3]  # bedlam convention

    global_orient = axis_angle_to_matrix(global_orient_w)
    body_pose = axis_angle_to_matrix(body_pose)
    transl = transl_w

    smplx_out = smplx(global_orient = global_orient.cuda(),
                        body_pose = body_pose.cuda(),
                        betas = betas.cuda(), 
                        transl = transl.cuda())
    smplx_verts = smplx_out.vertices
    lod_verts = smplx2lod6 @ smplx_verts
    vw = lod_verts

    T_w2c = get_T_w2c_from_wcparams(
        global_orient_w=global_orient_w,
        transl_w=transl_w,
        global_orient_c=global_orient_c,
        transl_c=transl_c,
        offset=data["skeleton"][0],
    ).cuda()
    R_cw = T_w2c[:, :3, :3]
    T_cw = T_w2c[:, :3, -1:]
    vc = vw @ R_cw.mT + T_cw.mT

    cam_k = data['cam_int'].cuda()
    v2d = vc @ cam_k.mT
    v2d = v2d[..., :2] / v2d[..., -1:]
    v2d = v2d.cpu()

    scene = mid.split('/')[3]
    seqnum = mid.split('/')[5].split('.')[0]
    imgdir = f'{image_dir }/{scene}/jpg/{seqnum}'
    imgfiles = sorted(glob(f'{imgdir}/*.jpg'))

    img = cv2.imread(imgfiles[0])
    bboxes = torch.stack([compute_xyxy_bbox_torch(p2d, img.shape[:2]) for p2d in v2d])
    cam_int = data['cam_int']

    # --- Make Dataloader
    phmr_ds = phmr_encoder.get_inference_dataset(imgfiles, bboxes, cam_int)
    phmr_dl = DataLoader(phmr_ds, batch_size=64, shuffle=False, collate_fn=lambda x: x)

    # --- Run PHMR
    all_features = []
    for inputs in phmr_dl:
        with torch.amp.autocast('cuda'):
            features = phmr_encoder(inputs)
            all_features.append(features)

    all_features = torch.cat(all_features, dim=0).cpu()

    # --- Save features
    imgfeat_dir = ds.mid_to_imgfeat_dir[mid]
    imgfeat_file = imgfeat_dir / mid2featname(mid)
    imgfeat_file = str(imgfeat_file).replace('imgfeats', 'phmrfeats')
    os.makedirs(os.path.dirname(imgfeat_file), exist_ok=True)

    item = {'features': all_features,
            'img_wh': (img.shape[1], img.shape[0]),
            'start_end': (start, end)}

    torch.save(item, imgfeat_file)