# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import cv2
from typing import Any, Dict, List, Tuple
import numpy as np
import contextlib
import torch
from tqdm import tqdm
from glob import glob
from decord import VideoReader, cpu
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import Dataset

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
phmr_path = os.path.join(current_dir, "../../third_party/PromptHMR") 
sys.path.insert(0, phmr_path)

from prompt_hmr.models.inference import prepare_batch
from prompt_hmr.core.config import parse_args
from prompt_hmr.models.phmr import PHMR
from prompt_hmr.models import components as HMR


class PHMREncoder(nn.Module):
    def __init__(self, model_dir):
        super().__init__()
        self.phmr = _load_model_from_folder(model_dir)
    
    @ torch.no_grad()
    def forward(self, inputs):
        batch = prepare_batch(inputs, img_size=896, interaction=False)
        output = self.extract_features(batch)
        features = torch.cat([f['features'] for f in output])
        return features
    
    @torch.no_grad()
    def extract_features(
        self, 
        batch: List[Dict[str, Any]],
        box_prompt: bool = True,
        kpt_prompt: bool = True,
        text_prompt: bool = True,
        mask_prompt: bool = True,
        interaction_prompt: bool = True,
    ) -> List[Dict[str, torch.Tensor]]:
        
        device = self.phmr.prompt_encoder._get_device()
        K = torch.cat([b['cam_int'] for b in batch]).to(device)

        images = torch.stack([x["image"] for x in batch], dim=0)
        images = images.to(device)
        image_embeddings = self.phmr.image_encoder(images)
        image_embeddings = self.phmr.cam_encoder(image_embeddings, K)

        outputs = []
        for i in range(len(images)):
            cam_int =  batch[i]['cam_int'].to(device)
            boxes = batch[i].get('boxes', None) if box_prompt else None
            kpts = batch[i].get('kpts', None) if kpt_prompt else None
            text = batch[i].get('text', None) if text_prompt else None
            masks = batch[i].get('masks', None) if mask_prompt else None
            interact = batch[i].get('interaction', False) if interaction_prompt else False
            
            img_pe = self.phmr.prompt_encoder.get_dense_pe()
            img_embed = image_embeddings[[i]]
            prompt_embed, dense_embed = self.phmr.prompt_encoder(boxes, text, kpts, masks)

            predictions = self.phmr.smpl_decoder(cam_int, img_embed, img_pe, prompt_embed, dense_embed, interact)
            output = {
                      'features': predictions[5],
                    }
            outputs.append(output)

        return outputs
    
    @staticmethod
    def get_inference_dataset(imgfiles, bboxes, cam_int):
        # only suitable for data with one person
        return InferenceDataset(imgfiles, bboxes, cam_int)
    

class InferenceDataset(Dataset):
    def __init__(self, source, bboxes, cam_int):
        self.bboxes = bboxes
        self.cam_int = cam_int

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

    def __getitem__(self, idx):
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

        boxes = self.bboxes[[idx]]
        cam_int = self.cam_int[[idx]]

        item = {
            'image_cv': img,
            'boxes': boxes,
            'cam_int': cam_int,
        }
        return item
    
    def __del__(self):
        # Explicitly release the reader
        if hasattr(self, 'video_reader') and self.video_reader is not None:
            del self.video_reader
    

def _load_model_from_folder(folder):
    cfg_path = os.path.join(folder, 'config.yaml')
    ckpt_path = os.path.join(folder, 'checkpoint.ckpt')

    # Load Config
    cfg = parse_args(['--cfg', cfg_path])

    # Load Weights
    checkpoint = torch.load(ckpt_path, map_location='cuda', weights_only=True)
    
    # Build & Load
    model = _build_custom_phmr(cfg)
    model = model.cuda()
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    model.eval()
    model.is_train = False
    
    return model


def _build_custom_phmr(cfg):
    """
    Builds PHMR with ClipEncoder explicitly disabled.
    """
    M = cfg.MODEL 
    
    image_encoder = HMR.ImageEncoder(M.BACKBONE, M.EMBED_DIM)
    
    cam_encoder = HMR.CameraEncoder(
        patch_size=M.PATCH_SIZE,
        img_size=M.IMG_SIZE
    )
    
    prompt_encoder = HMR.PromptEncoder(
        embed_dim=M.EMBED_DIM,
        input_image_size=(M.IMG_SIZE, M.IMG_SIZE),
        image_embedding_size=(M.IMG_SIZE // M.PATCH_SIZE, M.IMG_SIZE // M.PATCH_SIZE),
        clip_encoder=None,  # <--- Explicitly Disabled
        mask_prompt=M.MASK_PROMPT,
    )

    transformer = HMR.TwoWayTransformer(
        depth=M.DECODER_DEPTH,
        embedding_dim=M.EMBED_DIM,
        mlp_dim=M.MLP_DIM,
        num_heads=8,
        attention_block=M.TRANSFORMER
    )
    
    smpl_decoder = HMR.SMPLDecoder(
        transformer=transformer,
        transformer_dim=M.EMBED_DIM,
        smpl_head_hidden_dim=M.EMBED_DIM,
        smpl_head_depth=M.REGRESSOR_DEPTH,
        inverse_depth=M.INVERSE_DEPTH,
    )

    return PHMR(cfg, cam_encoder, image_encoder, prompt_encoder, smpl_decoder)