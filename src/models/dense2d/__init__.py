import os
import glob
import cv2
import numpy as np
from omegaconf import OmegaConf
from decord import VideoReader, cpu
import torch
from torch.utils.data import Dataset

from .tools.registry import load_checkpoint, load_model
from .tools import util_fn

aspect_ratio = 3/4
pixel_std = 200
scale_factor = 1.0


class InferenceDataset(Dataset):
    def __init__(self, source, bboxes, keypoints=None):
        self.bboxes = bboxes
        self.keypoints = keypoints
        self.imgsize = (384, 512)

        self.is_video = isinstance(source, str)
        self.video_reader = None # Placeholder for worker-specific instance

        if self.is_video:
            self.video_path = source
            vr = VideoReader(source)
            self.length = len(vr)
            del vr
        else:
            self.imgfiles = source
            self.length = len(source)

    def __len__(self):
        return self.length

    def __getitem__(self, idx, transform_only=False):
        if self.is_video:
            if self.video_reader is None:
                self.video_reader = VideoReader(self.video_path)
            img = self.video_reader[idx].asnumpy() 
        else:
            img_source = self.imgfiles[idx]
            if isinstance(img_source, str):
                img = cv2.imread(img_source)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img = img_source
                
        box = self.bboxes[idx]
        center, scale = util_fn.xyxy2cs(box, aspect_ratio=aspect_ratio, pixel_std=pixel_std, scale_factor=1.0)
        img_tensor = util_fn.process_cvimg(img.copy(), center, scale, self.imgsize, 
                                           transform_only=transform_only)
        
        if self.keypoints is None:
            kpts = np.zeros([17, 3])
        else:
            kpts = self.keypoints[idx]
            cond = kpts[:, :2]
            cond = util_fn.process_cond(cond, center, scale, self.imgsize)
            kpts = np.concatenate([cond[:,:2], kpts[:,2:]], axis=-1)

        img_tensor = torch.from_numpy(img_tensor).float()
        center = torch.from_numpy(center).float()
        scale = torch.from_numpy(scale).float()
        kpts = torch.from_numpy(kpts).float()

        return img_tensor, center, scale, kpts

    def __del__(self):
        # Explicitly release the reader
        if hasattr(self, 'video_reader') and self.video_reader is not None:
            del self.video_reader
    

class DKPModel():
    def __init__(self, ckpt_dir, device='cuda'):
        self.model = get_dkp_model(ckpt_dir, device)
        self.device = device
        self.imgsize = (384, 512)
    
    @torch.no_grad()
    def forward(self, ptimg, centers, scales, vitpose):
        vitpose = self.pad_vitpose(vitpose, 23)
        cond = vitpose[:,:,:2]
        cond_mask = vitpose[:,:,-1] < 0.5
       
        pred = self.model._forward(ptimg, cond, cond_mask)
        kps = pred["joints2d"].cpu().numpy()
        conf = pred["conf"].cpu().numpy()

        kps = np.concatenate((kps, np.ones_like(kps[..., :1])), axis=-1)
        kps = [util_fn.convert_kps_to_full_img(kp, center, scale, self.imgsize)
            for kp, center, scale in zip(kps, centers.numpy(), scales.numpy())]
        kps = np.stack(kps)

        kps[:,:,[-1]] = conf
    
        return kps
    
    def pad_vitpose(self, kpts, length):
        total_kpts = torch.zeros([len(kpts), length, 3]).to(kpts)
        total_kpts[:, :kpts.shape[1], :] = kpts
        return total_kpts
    
    @staticmethod
    def get_inference_dataset(imgfiles, bboxes, vitpose=None):
        ds = InferenceDataset(imgfiles, bboxes, vitpose)
        return ds
    

def get_dkp_model(ckpt_dir, device='cuda'):
    def register_resolver(name, func):
        try:
            OmegaConf.register_new_resolver(name, func)
        except Exception:
            pass

    register_resolver("mult", lambda x, y: x * y)
    register_resolver("if", lambda x, y, z: y if x else z)
    register_resolver("div", lambda x, y: x // y)
    register_resolver("eq", lambda a, b: a == b)
    register_resolver("leq", lambda a, b: a >= b)
    register_resolver("concat", lambda x: np.concatenate(x))
    register_resolver("sorted", lambda x: np.argsort(x))

    ckpt = f'{ckpt_dir}/checkpoints'
    cfg = f'{ckpt_dir}/config.yaml'
    cfg = OmegaConf.load(cfg)

    model = load_model(cfg, device)
    model = load_checkpoint(model, ckpt)
    model.eval()
    
    return model