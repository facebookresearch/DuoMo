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

from pipeline.vitpose import ViTPose
from pipeline.dense2d import DKPModel
from pipeline.vitpose.imutils import boxes_2_cs, crop_pad_resize, keypoints_to_bbox
from pipeline.utils import compute_xyxy_bbox_torch, video2frames


with contextlib.redirect_stdout(None):
    smplx2lod6 = joblib.load(SMPLX_TO_LO6D).to_dense().cuda()


smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g, num_pca_comps=12).cuda() for g in ['neutral', 'male', 'female']}

def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

def main(s: int = None, 
         e: int = None):

    # vitpose & DKP
    vitpose = ViTPose(size='huge', pretrain=True).cuda()
    model_dkp = DKPModel('data/pretrain/encdec_Cond-ViT-Large-verts_595', device='cuda')

    # 3DPW Test
    os.makedirs(f'{DATA_BASE_PATH}/GVHMR/3DPW/labels_lod6_test', exist_ok=True)

    root = f'{DATA_BASE_PATH}/GVHMR/3DPW/hmr4d_support'
    annfile = f'{root}/test_3dpw_gt_labels.pt'
    ann = torch.load(annfile)
    seqs = [k for k in ann]
    print('Running DKP on 3DPW ...')

    for seq in tqdm(seqs):
        seqdata = ann[seq]

        seqname = seqdata['vname']
        gender = seqdata['gender']
        smplx_params = seqdata['smpl_params']
        valid = seqdata['mask_wham']

        cam_k = seqdata['K_fullimg'].cuda()
        cam_ext = seqdata['T_w2c'].cuda()

        global_orient = smplx_params['global_orient'].unflatten(-1,(-1,3)).cuda()
        body_pose = smplx_params['body_pose'].unflatten(-1,(-1,3)).cuda()
        betas = smplx_params['betas'].cuda()
        transl = smplx_params['transl'].cuda()

        imgdir = f'{DATA_BASE_PATH}/3dpw/imageFiles/{seqname}'
        imgfiles = sorted(glob(f'{imgdir}/*.jpg'))

        global_orient = axis_angle_to_matrix(global_orient)
        body_pose = axis_angle_to_matrix(body_pose)

        betas_out = smpls[gender](betas=betas)
        betas_verts = betas_out.vertices.cpu()
        height = (betas_verts[:, :, 1].max(dim=1)[0] - 
                betas_verts[:, :, 1].min(dim=1)[0])

        smpl_out = smpls[gender](global_orient=global_orient, body_pose=body_pose,
                                betas=betas, transl=transl)

        vm = smpl_out.vertices

        R = cam_ext[...,:3, :3]
        T = cam_ext[...,:3, -1:]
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
        proc_data = {}
        proc_data['height'] = height
        proc_data['vitpose'] = keypoints
        proc_data['lo6d_mesh2d'] = dkp
        proc_data['cam_k'] = cam_k.cpu()
        proc_data['cam_ext'] = cam_ext.cpu()
        proc_data['valid'] = valid

        lod_file = f'{DATA_BASE_PATH}/GVHMR/3DPW/labels_lod6_test/{seq}.pt'
        torch.save(proc_data, lod_file)

    return

if __name__ == "__main__":
    tyro.cli(main)