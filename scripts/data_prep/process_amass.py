# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import torch
import joblib
from tqdm import tqdm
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
from hmr4d.utils.geo.hmr_global import get_tgtcoord_rootparam


""" AMASS """
# GVHMR dataset annotations
ann_path = f'{DATA_BASE_PATH}/GVHMR/AMASS/hmr4d_support/smplxpose_v2.pth'
save_dir = f'{DATA_BASE_PATH}/GVHMR/AMASS/labels_lod6'
os.makedirs(save_dir, exist_ok=True)

motion_files = torch.load(ann_path)
keys = [k for k in motion_files]

# Adding LOD6 mesh + body height
for k in tqdm(keys):
    data = motion_files[k]
    seqname = os.path.splitext(os.path.basename(k))[0]

    global_orient = data['pose'][:,:3]
    body_pose = data['pose'][:,3:].reshape(-1,21,3)
    betas = data['beta'].expand(len(body_pose), -1)
    transl = data['trans']

    global_orient, transl, _ = get_tgtcoord_rootparam(global_orient, transl, tsf="az->ay")
    global_orient = axis_angle_to_matrix(global_orient)
    body_pose = axis_angle_to_matrix(body_pose)

    smplx_out = smplx(global_orient = global_orient.cuda(),
                      body_pose = body_pose.cuda(),
                      betas = betas.cuda(), 
                      transl = transl.cuda())
    smplx_joints = smplx_out.joints[:, :22]
    smplx_verts = smplx_out.vertices
    lod_verts = smplx2lod6 @ smplx_verts

    betas_out = smplx(betas = betas[[0]].cuda())
    betas_verts = betas_out.vertices[0]
    height = (betas_verts[:, 1].max() - 
              betas_verts[:, 1].min())

    item = {'smplx_joints': smplx_joints.detach().cpu(),
            'lod_verts': lod_verts.detach().cpu(),
            'height': height.detach().cpu(),}
    
    torch.save(item, f'{save_dir}/{seqname}.pt')