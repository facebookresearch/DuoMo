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
from pytorch3d.transforms import axis_angle_to_matrix 

sys.path.append('.')
sys.path.append('src')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from smplx import SMPLLayer as SMPL
from smplx import SMPLXLayer as SMPLX
from src.utils.system_paths import DATA_BASE_PATH
from src.data.bedlan_feat_dataloader import BedlamDataset


with contextlib.redirect_stdout(None):
    smplx2smpl = torch.tensor(joblib.load(SMPLX2SMPL)['matrix']).float().cuda()
    smplx = SMPLX(SMPLX_MODEL_DIR).cuda()
    smpl  = SMPL(SMPL_MODEL_DIR).cuda()
    smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g).cuda() for g in ['neutral', 'male', 'female']}
    smplx2lod6 = joblib.load(SMPLX2LOD).to_dense().cuda()


# -- save preprocess --
root = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/hmr4d_support'
data_dir = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/labels_lod6'
ds = BedlamDataset(root, data_dir, seq_len=120)

motion_files = ds.motion_files
all_seqs = [k for k in motion_files]

# original annfiles
ann_dir = f"{DATA_BASE_PATH}/bedlam/labels"
annfiles = sorted(glob(f'{ann_dir}/*.npz'))
scene2annfile = {ann.split('/')[6][:-4]: ann for ann in annfiles}

for i, seq in enumerate(tqdm(all_seqs)):
    scene = seq.split('/')[3]
    subidx = seq.split('/')[-1].split('-')[1]
    seqidx = seq.split('/')[-1].split('-')[0][:-4]

    # --- Original annotations
    annfile = scene2annfile[scene]
    anns = np.load(annfile, allow_pickle=True)
    seqs = np.array([name.split('/')[0] for name in anns['imgname']])
    valid = seqidx == seqs
    is_sub = (anns['sub']==subidx) * valid

    smplx_face_pose = torch.tensor(anns['pose_world'][:,22*3: 25*3][is_sub])
    smplx_hand_pose = torch.tensor(anns['pose_world'][:,25*3:][is_sub])
    lh = smplx_hand_pose[:, :45].reshape(-1,15,3)
    rh = smplx_hand_pose[:, 45:].reshape(-1,15,3)
    lh = axis_angle_to_matrix(lh)
    rh = axis_angle_to_matrix(rh)

    # --- GVHMR 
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
                      transl = transl.cuda(),
                      left_hand_pose = lh.cuda(),
                      right_hand_pose = rh.cuda(),  # Should add face params
                      )
    smplx_joints = smplx_out.joints[:, :22]
    smplx_verts = smplx_out.vertices
    lod_verts = smplx2lod6 @ smplx_verts
    vw = lod_verts.cpu()

    # --- Update LOD with hand 
    lod_file = f'{data_dir}/{seqname}.pt'
    proc_data = torch.load(lod_file)
    proc_data['lod_verts'] = vw
    torch.save(proc_data, lod_file)

    # --- Debug
    # scene = seq.split('/')[3]
    # seqnum = seq.split('/')[5].split('.')[0]
    # imgdir = f'{DATA_BASE_PATH}/bedlam/images/{scene}/jpg/{seqnum}'
    # imgfiles = sorted(glob(f'{imgdir}/*.jpg'))

    # T_w2c = proc_data['T_w2c']
    # vw = proc_data['lod_verts']
    # R_cw = T_w2c[:, :3, :3]
    # T_cw = T_w2c[:, :3, -1:]
    # vc = vw @ R_cw.mT + T_cw.mT

    # cam_k = data['cam_int']
    # v2d = vc @ cam_k.mT
    # v2d = v2d[..., :2] / v2d[..., -1:]

    # break