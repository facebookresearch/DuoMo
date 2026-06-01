# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
import numpy as np
from einops import repeat
from src.utils.rotation_conversions import axis_angle_to_matrix

import torch
from torch.utils.data import Dataset


class ThreedpwDataset(Dataset):

    def __init__(self, root, data_dir, seq_len=200, logger=None, **kwargs):
        # Path
        self.root = Path(root)
        self.seq_len = seq_len
        self.data_dir = data_dir
        self.min_motion_frames = 100
        self.max_motion_frames = seq_len

        self._load_dataset()
        self._get_idx2meta()
        
        if logger is not None:
            logger.info(
                f"[threedpw_dataloader.py] lazy loaded 3DPW with {len(self.idx2meta)} sequences"
            )

    def _load_dataset(self):
        self.train_labels = torch.load(self.root / "train_3dpw_gt_labels.pt", weights_only=False)
        self.refit_smplx = torch.load(self.root / "train_refit_smplx.pt", weights_only=False)
        if True:  # Remove clips that have obvious error
            update_list = {
                "courtyard_basketball_00_1": [(0, 300), (340, 468)],
                "courtyard_laceShoe_00_0": [(0, 620), (780, 931)],
                "courtyard_rangeOfMotions_00_1": [(0, 370), (410, 601)],
                "courtyard_shakeHands_00_1": [(0, 100), (120, 391)],
            }
            for k, v in update_list.items():
                self.refit_smplx[k]["valid_range_list"] = v

        self.f_img_folder = self.root / "imgfeats/3dpw_train_smplx_refit"
    

    def _get_idx2meta(self):
        # We expect to see the entire sequence during one epoch,
        # so each sequence will be sampled max(SeqLength // MotionFrames, 1) times
        seq_lengths = []
        self.idx2meta = []
        for vid in self.refit_smplx:
            valid_range_list = self.refit_smplx[vid]["valid_range_list"]
            for start, end in valid_range_list:
                seq_length = end - start
                num_samples = max(seq_length // self.max_motion_frames, 1)
                seq_lengths.append(seq_length)
                self.idx2meta.extend([(vid, start, end)] * num_samples)
        minutes = sum(seq_lengths) / 25 / 60


    def __len__(self):
        return len(self.idx2meta)
    
    def __getitem__(self, idx):
        data = self._load_data(idx)

        # Image feature
        imgfeat = data['f_imgseq']

        # New item (static camera for V1)
        width, height = data['img_wh']
        vc = data['lod_verts']                   # only vc available for 3dpw
        v2d = data['lo6d_mesh2d'][...,:2]
        cam_k = data['K_fullimg'].view(-1, 3, 3) # (1, 3, 3)
        cam_ext = data['T_w2c']                  # (F, 4, 4)
        body_height = data['height']

        # camera ext (3dpw) is not accurate. replace.
        cam_ext[:, :3, :3] = torch.eye(3)
        cam_ext[:, :3, -1:] = 0

        # camera motion
        cam_motion = torch.zeros([self.seq_len, 3, 4])
        cam_motion[...,:3,:3] = torch.eye(3)

        # repeat to length
        vc = repeat_to_max_len(vc, self.seq_len, dim=0)
        v2d = repeat_to_max_len(v2d, self.seq_len, dim=0)
        cam_k = repeat_to_max_len(cam_k, self.seq_len, dim=0)
        cam_ext = repeat_to_max_len(cam_ext, self.seq_len, dim=0)
        imgfeat = repeat_to_max_len(imgfeat, self.seq_len, dim=0)
    
        length = torch.tensor(self.seq_len)
        pose2mesh = torch.tensor(0)
        world2cam = torch.tensor(0)
        img_bound = torch.tensor([0, 0, width, height])
        valid = torch.ones([self.seq_len]).long()

        item = {'dataset': '3dpw_feat',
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


    def _load_data(self, idx):
        data = {}
        vid, range1, range2 = self.idx2meta[idx]

        # Random select a subset
        mlength = range2 - range1
        min_motion_len = self.min_motion_frames
        max_motion_len = self.max_motion_frames

        if mlength < min_motion_len:  # this may happen, the minimal mlength is around 30
            start = range1
            length = mlength
        else:
            effect_max_motion_len = min(max_motion_len, mlength)
            length = np.random.randint(min_motion_len, effect_max_motion_len + 1)  # [low, high)
            start = np.random.randint(range1, range2 - length + 1)
        end = start + length
        data["length"] = length

        # Select motion subset
        data["K_fullimg"] = self.train_labels[vid]["K_fullimg"]
        data["T_w2c"] = self.train_labels[vid]["T_w2c"][start:end]

        # Img (as feature):
        f_img_dict = self.f_img_folder / f"{vid}.pt"
        f_img_dict = str(f_img_dict).replace('imgfeats', 'phmrfeats')
        f_img_dict = torch.load(f_img_dict)
        data["f_imgseq"] = f_img_dict["features"][start:end].float()  # (F, 3)
        data["img_wh"] = f_img_dict["img_wh"]  # (2)


        # Preprocessed SMPLX and LOD data
        proc_data = torch.load(f'{self.data_dir}/{vid}.pt')
        data['smplx_joints'] = proc_data['smplx_joints'][start:end]
        data['lod_verts'] = proc_data['lod_verts_c'][start:end]
        data['lo6d_mesh2d'] = proc_data['lo6d_mesh2d'][start:end]
        data['height'] = proc_data['height']

        return data
    

    def _proc_data(self, idx):
        ''' Only use to generate data to disk '''
        mid = self.idx2meta[idx]
        data = self._load_data(idx)

        seq = mid
        seqname = '_'.join(seq.split('/')[3:])
       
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

        smplx_out = self.smplx(global_orient = global_orient.cuda(),
                            body_pose = body_pose.cuda(),
                            betas = betas.cuda(), 
                            transl = transl.cuda())
        smplx_joints = smplx_out.joints[:, :22]
        smplx_verts = smplx_out.vertices
        lod_verts = self.smplx2lod6 @ smplx_verts
        vw = lod_verts

        T_w2c = get_T_w2c_from_wcparams(
            global_orient_w=global_orient_w,
            transl_w=transl_w,
            global_orient_c=global_orient_c,
            transl_c=transl_c,
            offset=data["skeleton"][0],
        )  # (F, 4, 4)

        item = {'smplx_joints': smplx_joints.detach().cpu(),
                'lod_verts': lod_verts.detach().cpu(),
                'T_w2c': T_w2c.detach().cpu()}
        
        return item
    

    @staticmethod
    def get_img_bound(W, H):
        """
        Given original image width (W) and height (H), img bound
        [x_min, y_min, x_max, y_max].

        The output is in the original image coordinate space.
        """

        return [0, 0, W, H]


def get_T_w2c_from_wcparams(global_orient_w, transl_w, global_orient_c, transl_c, offset):
    """
    Args:
        global_orient_w: torch.tensor, (F, 3)
        transl_w: torch.tensor, (F, 3)
        global_orient_c: torch.tensor, (F, 3)
        transl_c: torch.tensor, (F, 3)
        offset: torch.tensor, (*, 3)
    Returns:
        T_w2c: torch.tensor, (F, 4, 4)
    """
    assert global_orient_w.shape == transl_w.shape and len(global_orient_w.shape) == 2
    assert global_orient_c.shape == transl_c.shape and len(global_orient_c.shape) == 2

    R_w = axis_angle_to_matrix(global_orient_w)  # (F, 3, 3)
    t_w = transl_w  # (F, 3)
    R_c = axis_angle_to_matrix(global_orient_c)  # (F, 3, 3)
    t_c = transl_c  # (F, 3)

    R_w2c = R_c @ R_w.transpose(-1, -2)  # (F, 3, 3)
    t_w2c = t_c + offset - torch.einsum("fij,fj->fi", R_w2c, t_w + offset)  # (F, 3)
    T_w2c = torch.eye(4, device=global_orient_w.device).repeat(R_w.size(0), 1, 1)  # (F, 4, 4)
    T_w2c[..., :3, :3] = R_w2c  # (F, 3, 3)
    T_w2c[..., :3, 3] = t_w2c  # (F, 3)
    return T_w2c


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