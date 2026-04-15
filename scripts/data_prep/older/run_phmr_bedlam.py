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

from pipeline.prompt_hmr import load_model_from_folder
from pipeline.prompt_hmr.models.inference import prepare_batch


with contextlib.redirect_stdout(None):
    smplx2smpl = torch.tensor(joblib.load(SMPLX2SMPL)['matrix']).float().cuda()
    smplx = SMPLX(SMPLX_MODEL_DIR).cuda()
    smpl  = SMPL(SMPL_MODEL_DIR).cuda()
    smpls = {g:SMPL(SMPL_MODEL_DIR, gender=g).cuda() for g in ['neutral', 'male', 'female']}
    smplx2lod6 = joblib.load(SMPLX2LOD).to_dense().cuda()


def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor


def compute_xyxy_bbox_torch(points: torch.Tensor, image_shape: tuple) -> torch.Tensor:
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points should be of shape (N, 2)")

    x_min = torch.min(points[:, 0])
    y_min = torch.min(points[:, 1])
    x_max = torch.max(points[:, 0])
    y_max = torch.max(points[:, 1])

    h, w = image_shape
    dtype = points.dtype
    device = points.device

    x_min = torch.clamp(x_min, 0, w - 1)
    y_min = torch.clamp(y_min, 0, h - 1)
    x_max = torch.clamp(x_max, 0, w - 1)
    y_max = torch.clamp(y_max, 0, h - 1)

    return torch.tensor([x_min, y_min, x_max, y_max], dtype=dtype, device=device)


class InferenceDataset(Dataset):
    def __init__(self, imgfiles, bboxes, cam_int):
        self.imgfiles = imgfiles
        self.bboxes = bboxes
        self.cam_int = cam_int

    def __len__(self):
        return len(self.imgfiles)

    def __getitem__(self, idx):
        img = cv2.imread(self.imgfiles[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        boxes = self.bboxes[[idx]]
        cam_int = self.cam_int[[idx]]

        item = {
            'image_cv': img,
            'boxes': boxes,
            'cam_int': cam_int,
        }
        return item


def main(s: int = None, 
         e: int = None):

    phmr = load_model_from_folder('data/pretrain/phmr')

    root = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/hmr4d_support'
    data_dir = f'{DATA_BASE_PATH}/GVHMR/BEDLAM/labels_lod6'
    ds = BedlamDataset(root, data_dir, seq_len=120)

    mids = ds.idx2meta[s:e]
    print(f'Run from {s} to {e}')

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
        imgdir = f'{DATA_BASE_PATH}/bedlam/images/{scene}/jpg/{seqnum}'
        imgfiles = sorted(glob(f'{imgdir}/*.jpg'))

        img = cv2.imread(imgfiles[0])
        bboxes = torch.stack([compute_xyxy_bbox_torch(p2d, img.shape[:2]) for p2d in v2d])
        cam_int = data['cam_int']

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
        imgfeat_dir = ds.mid_to_imgfeat_dir[mid]
        imgfeat_file = imgfeat_dir / mid2featname(mid)
        imgfeat_file = str(imgfeat_file).replace('imgfeats', 'phmrfeats')
        os.makedirs(os.path.dirname(imgfeat_file), exist_ok=True)

        item = {'features': all_features,
                'img_wh': (img.shape[1], img.shape[0]),
                'start_end': (start, end)}

        torch.save(item, imgfeat_file)

    return

if __name__ == "__main__":
    tyro.cli(main)