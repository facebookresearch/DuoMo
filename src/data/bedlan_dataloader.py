# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
import numpy as np
import torch
from einops import repeat
from torch.utils.data import Dataset
from .camera_motion import compute_camera_motion


class BedlamDataset(Dataset):

    MIDINDEX_TO_LOAD = {
        "all60": ("mid_to_valid_range_all60.pt", "imgfeats/bedlam_all60"),
        "maxspan60": ("mid_to_valid_range_maxspan60.pt", "imgfeats/bedlam_maxspan60"),
    }

    def __init__(self, root, data_dir, seq_len=200, mid_indices=["all60", "maxspan60"], logger=None, **kwargs):
        self.root = Path(root)
        self.seq_len = seq_len
        self.data_dir = data_dir
        self.mid_indices = mid_indices
        self.min_motion_frames = 100
        self.max_motion_frames = seq_len

        self._load_dataset()
        self._get_idx2meta()
        
        if logger is not None:
            logger.info(
                f"[bedlam_dataloader.py] lazy loaded bedlam with {len(self.idx2meta)} sequences"
            )

    def _load_dataset(self):
        # Load mid to valid range
        self.mid_to_valid_range = {}
        self.mid_to_imgfeat_dir = {}
        for m in self.mid_indices:
            fn, feat_dir = self.MIDINDEX_TO_LOAD[m]
            mid_to_valid_range_ = torch.load(self.root / fn)
            self.mid_to_valid_range.update(mid_to_valid_range_)
            self.mid_to_imgfeat_dir.update({mid: self.root / feat_dir for mid in mid_to_valid_range_})

        # Load motionfiles
        self.motion_files = torch.load(self.root / "smplpose_v2.pth")
    

    def _get_idx2meta(self):
        self.idx2meta = list(self.mid_to_valid_range.keys())

    def __len__(self):
        return len(self.idx2meta)
    
    def __getitem__(self, idx):
        data = self.load_data(idx)

        # Image feature
        imgfeat = data['f_imgseq']

        # New item (static camera for V1)
        width, height = data['img_wh']
        vw = data['lod_verts']
        v2d = data['lo6d_mesh2d'][...,:2]
        cam_k = data['cam_int']
        cam_ext = data['T_w2c']  # (F, 4, 4)
        body_height = data['height']
        
        R_cw = cam_ext[...,:3,:3]
        t_cw = cam_ext[...,:3,-1:]
        vc = vw @ R_cw.mT + t_cw.mT

        # camera motion
        cam_motion = compute_camera_motion(cam_ext)

        # repeat to length
        vc = repeat_to_max_len(vc, self.seq_len, dim=0)
        v2d = repeat_to_max_len(v2d, self.seq_len, dim=0)
        cam_k = repeat_to_max_len(cam_k, self.seq_len, dim=0)
        cam_ext = repeat_to_max_len(cam_ext, self.seq_len, dim=0)
        imgfeat = repeat_to_max_len(imgfeat, self.seq_len, dim=0)
        cam_motion = repeat_to_max_len(cam_motion, self.seq_len, dim=0)
    
        length = torch.tensor(self.seq_len)
        pose2mesh = torch.tensor(0)
        world2cam = torch.tensor(0)
        img_bound = torch.tensor([0, 0, width, height])
        valid = torch.ones([self.seq_len]).long()

        item = {'dataset': 'bedlam',
                'length': length,
                'imgfeat': imgfeat,
                'body_height': body_height,
                'cam_k': cam_k,
                'cam_ext': cam_ext[...,:3,:4],
                'pose2mesh': pose2mesh,
                'world2cam': world2cam,
                'lo6d_mesh': vc,
                'lo6d_mesh2d': v2d,
                'img_bound': img_bound,
                'valid': valid,
                'cam_motion': cam_motion}
        
        return item
    

    def load_data(self, idx):
        mid = self.idx2meta[idx]
        seqname = '_'.join(mid.split('/')[3:])
        data = self.motion_files[mid].copy()

        # Random select a subset
        range1, range2 = self.mid_to_valid_range[mid]  # [range1, range2)
        mlength = range2 - range1
        min_motion_len = self.min_motion_frames
        max_motion_len = self.max_motion_frames

        if mlength < min_motion_len:  # the minimal mlength is 30 when generating data
            start = range1
            length = mlength
        else:
            effect_max_motion_len = min(max_motion_len, mlength)
            length = np.random.randint(min_motion_len, effect_max_motion_len + 1)  # [low, high)
            start = np.random.randint(range1, range2 - length + 1)

        end = start + length
        data["length"] = length

        # Update data to a subset
        for k, v in data.items():
            if isinstance(v, torch.Tensor) and len(v.shape) > 1 and k != "skeleton":
                data[k] = v[start:end]

        # Load img(as feature) : {mid -> 'features', 'bbx_xys', 'img_wh', 'start_end'}
        imgfeat_dir = self.mid_to_imgfeat_dir[mid]
        f_img_dict = imgfeat_dir / mid2featname(mid)
        f_img_dict = str(f_img_dict).replace('imgfeats', 'phmrfeats')
        f_img_dict = torch.load(f_img_dict)

        # remap (start, end)
        start_mapped = start - f_img_dict["start_end"][0]
        end_mapped = end - f_img_dict["start_end"][0]

        data["f_imgseq"] = f_img_dict["features"][start_mapped:end_mapped].float()  # (L, 1024)
        data["img_wh"] = f_img_dict["img_wh"]  # (2)

        # Preprocessed SMPLX and LOD data
        proc_data = torch.load(f'{self.data_dir}/{seqname}.pt')

        data['smplx_joints'] = proc_data['smplx_joints'][start:end]
        data['lod_verts'] = proc_data['lod_verts'][start:end]
        data['lo6d_mesh2d'] = proc_data['lo6d_mesh2d'][start:end]
        data['T_w2c'] = proc_data['T_w2c'][start:end]
        data['height'] = proc_data['height']
    
        return data    
    
    
    @staticmethod
    def get_img_bound(W, H):
        """
        Given original image width (W) and height (H), img bound
        [x_min, y_min, x_max, y_max].

        The output is in the original image coordinate space.
        """

        return [0, 0, W, H]


def mid2featname(mid):
    """featname = {scene}/{seqsubj} """
    scene = mid.split("/")[-3]
    seqsubj = mid.split("/")[-1]
    featname = f"{scene}/{seqsubj}.pt"
    return featname


def repeat_to_max_len(x, max_len, dim=0):
    """Repeat last frame to max_len along dim"""
    if x.shape[dim] == max_len:
        return x
    elif x.shape[dim] < max_len:
        x = x.clone()
        x = x.transpose(0, dim)
        x = torch.cat([x, repeat(x[-1:], "b ... -> (b r) ...", r=max_len - x.shape[0])])
        x = x.transpose(0, dim)
        return x
    else:
        raise ValueError(f"Unexpected length v.s. max_len: {x.shape[0]} v.s. {max_len}")