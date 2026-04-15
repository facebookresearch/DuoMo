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

from torch.amp import autocast
from pipeline.prompt_hmr import load_model_from_folder, InferenceDataset
from pipeline.prompt_hmr.models.inference import prepare_batch
from pipeline.utils import compute_xyxy_bbox_torch
from pipeline.vitpose.imutils import boxes_2_cs, crop_pad_resize, keypoints_to_bbox


with contextlib.redirect_stdout(None):
    smplx2lod6 = joblib.load(SMPLX2LOD).to_dense().cuda()

smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g, num_pca_comps=12).cuda() for g in ['neutral', 'male', 'female']}

def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

def main(s: int = None, 
         e: int = None):

    # PHMR
    phmr = load_model_from_folder('data/pretrain/phmr')

    # 3DPW Test
    os.makedirs(f'{DATA_BASE_PATH}/GVHMR/3DPW/labels_lod6_test', exist_ok=True)

    root = f'{DATA_BASE_PATH}/GVHMR/3DPW/hmr4d_support'
    annfile = f'{root}/test_3dpw_gt_labels.pt'
    ann = torch.load(annfile)
    seqs = [k for k in ann]
    print('Running PHMR on 3DPW ...')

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
        cam_int = cam_k.cpu().expand(len(imgfiles), -1, -1)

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

        # --- Save LOD files
        lod_file = f'{DATA_BASE_PATH}/GVHMR/3DPW/labels_lod6_test/{seq}.pt'

        proc_data = torch.load(lod_file)
        proc_data['bboxes'] = bboxes
        proc_data['features'] = all_features
        torch.save(proc_data, lod_file)

    return

if __name__ == "__main__":
    tyro.cli(main)