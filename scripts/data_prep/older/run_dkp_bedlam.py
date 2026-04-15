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
from src.data.bedlan_feat_dataloader import BedlamDataset, get_T_w2c_from_wcparams, mid2featname

from pipeline.vitpose import ViTPose
from pipeline.dense2d import DKPModel
from pipeline.vitpose.imutils import boxes_2_cs, crop_pad_resize, keypoints_to_bbox
from pipeline.utils import compute_xyxy_bbox_torch, video2frames


with contextlib.redirect_stdout(None):
    smplx2smpl = torch.tensor(joblib.load(SMPLX2SMPL)['matrix']).float().cuda()
    smplx = SMPLX(SMPLX_MODEL_DIR).cuda()
    smpl  = SMPL(SMPL_MODEL_DIR).cuda()
    smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g).cuda() for g in ['neutral', 'male', 'female']}
    smplx2lod6 = joblib.load(SMPLX2LOD).to_dense().cuda()


def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor


def main(s: int = None, 
         e: int = None):

    # vitpose & DKP
    vitpose = ViTPose(size='huge', pretrain=True).cuda()
    model_dkp = DKPModel('data/pretrain/encdec_Cond-ViT-Large-verts_595', device='cuda')

    root = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/hmr4d_support'
    data_dir = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/labels_lod6'
    ds = BedlamDataset(root, data_dir, seq_len=120)

    mids = ds.idx2meta[s:e]
    print(f'Run from {s} to {e}')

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
        lod_file = f'{ds.data_dir}/{seqname}.pt'
        proc_data = torch.load(lod_file)
        proc_data['vitpose'] = keypoints
        proc_data['lo6d_mesh2d'] = dkp

        torch.save(proc_data, lod_file)

    return

if __name__ == "__main__":
    tyro.cli(main)