# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
phmr_path = os.path.join(current_dir, "../../third_party/PromptHMR/pipeline")
sys.path.insert(0, phmr_path)
from spec.cam_calib import CameraRegressorNetwork, convert_preds_to_angles


def est_video_gravity(video_path, model_path):
    cap = cv2.VideoCapture(video_path)
    ret, image = cap.read()
    cap.release()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    spec_model = SPECCameraEstimator(model_path)
    cam_calib = spec_model(image)
    cam_gravity = {'pitch': cam_calib['pitch'],
                   'roll': cam_calib['roll']} 

    return cam_gravity


def est_image_gravity(image, model_path):
    if isinstance(image, str):
        image = cv2.imread(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    spec_model = SPECCameraEstimator(model_path)
    cam_calib = spec_model(image)
    cam_gravity = {'pitch': cam_calib['pitch'],
                   'roll': cam_calib['roll']} 
    
    return cam_gravity


class SPECCameraEstimator:
    def __init__(self, checkpoint_path, device='cuda'):
        self.device = device
        self.model = CameraRegressorNetwork(
            backbone='resnet50',
            num_fc_layers=1,
            num_fc_channels=1024,
        ).to(self.device)

        self._load_checkpoint(checkpoint_path)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])

    def _load_checkpoint(self, ckpt_path):
        """Loads weights, handling 'state_dict' and Lightning prefixes."""
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint.get('state_dict', checkpoint)
        
        # Strip 'model.' or 'net.' prefixes often added by PyTorch Lightning
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace('model.', '').replace('net.', '') 
            new_state_dict[name] = v
            
        self.model.load_state_dict(new_state_dict, strict=True)

    @torch.no_grad()
    def __call__(self, image):
        """
        Args:
            image: Numpy array (H, W, 3) in RGB format.
        """
        # Capture original dimensions for focal length calculation
        orig_h, orig_w = image.shape[:2]

        # Preprocess
        # Convert Numpy -> PIL -> Tensor -> Normalize
        if isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image)
        else:
            pil_img = image # Assume it's already PIL
            
        img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device).float()

        # Inference
        preds = self.model(img_tensor)

        # Post-process predictions
        # SPEC uses a 'softargmax' loss by default which returns distributions
        # We need to convert these raw outputs to angles.
        pred_vfov, pred_pitch, pred_roll = convert_preds_to_angles(
            *preds, loss_type='softargmax_l2'
        )

        # Extract scalar values from tensors
        vfov = pred_vfov.detach().cpu().numpy().item()
        pitch = pred_pitch.detach().cpu().numpy().item()
        roll = pred_roll.detach().cpu().numpy().item()

        # Calculate Focal Length in Pixels
        # Formula: f_pix = (Height / 2) / tan(vfov / 2)
        f_pix = (orig_h / 2.0) / np.tan(vfov / 2.0)

        return {
            'vfov': vfov,
            'pitch': pitch,
            'roll': roll,
            'f_pix': f_pix,
        }