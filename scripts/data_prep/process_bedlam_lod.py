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
from src.utils.rotation_conversions import axis_angle_to_matrix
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


""" BEDLAM """
# -- GVHMR dataset annotation --
root = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/hmr4d_support'
ann_path = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/hmr4d_support/smplpose_v2.pth'
data_dir = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/labels_lod6'
os.makedirs(data_dir, exist_ok=True)

motion_files = torch.load(ann_path)
all_seqs = [k for k in motion_files]

for i, seq in enumerate(tqdm(all_seqs)):
    seqname = '_'.join(seq.split('/')[3:])
    data = motion_files[seq]

    body_pose = data['pose'][:,3:].reshape(-1,21,3)
    betas = data['beta'].expand(len(body_pose), -1)

    global_orient_w = data["pose"][:, :3]  
    transl_w = data["trans"]  

    global_orient_c = data["global_orient_incam"] 
    transl_c = data["trans_incam"] + data["cam_ext"][:, :3, 3]  # bedlam convention

    # Vertices
    global_orient = axis_angle_to_matrix(global_orient_w)
    body_pose = axis_angle_to_matrix(body_pose)
    transl = transl_w

    smplx_out = smplx(global_orient = global_orient.cuda(),
                      body_pose = body_pose.cuda(),
                      betas = betas.cuda(), 
                      transl = transl.cuda())
    smplx_joints = smplx_out.joints[:, :22]
    smplx_verts = smplx_out.vertices
    lod_verts = smplx2lod6 @ smplx_verts
    vw = lod_verts

    T_w2c = get_T_w2c_from_wcparams(
        global_orient_w=global_orient_w,
        transl_w=transl_w,
        global_orient_c=global_orient_c,
        transl_c=transl_c,
        offset=data["skeleton"][0],
    )  # (F, 4, 4)

    betas_out = smplx(betas = betas[[0]].cuda())
    betas_verts = betas_out.vertices[0]
    height = (betas_verts[:, 1].max() - 
              betas_verts[:, 1].min())
    
    item = {'smplx_joints': smplx_joints.detach().cpu(),
            'lod_verts': lod_verts.detach().cpu(),
            'height': height.detach().cpu(),
            'T_w2c': T_w2c.detach().cpu()}
    
    torch.save(item, f'{data_dir}/{seqname}.pt')