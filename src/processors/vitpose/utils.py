# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import cv2
import numpy as np
from decord import VideoReader
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Normalize, ToTensor, Compose


class InferenceDataset(Dataset):
    def __init__(self, source, bboxes):
        self.bboxes = bboxes
        self.normalize_img = Compose([
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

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
            # 1. Initialize VideoReader inside the worker process (Lazy Loading)
            # 2. Get the frame (Decord handles seeking efficiently)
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

        # --- Standard Processing ---
        boxes = self.bboxes[[idx]]
        center, scale = boxes_2_cs(boxes[:,:4])
        xyxy = np.concatenate([center-scale[:,None]*100, 
                                center+scale[:,None]*100], axis=1)
        
        crops = [crop_pad_resize(img, box, (256,256)) for box in xyxy]

        crop = self.normalize_img(crops[0])
        center = torch.tensor(center[0]).float()
        scale = torch.tensor(scale[0]).float()
        
        return crop, center, scale
    
    
def crop_pad_resize(img: np.ndarray,
                    bbox: tuple[int, int, int, int],
                    out_wh: tuple[int, int],
                    interp: int = cv2.INTER_AREA,
                    pad_value: int | tuple[int,int,int] = 0) -> np.ndarray:
    """
    Crop an arbitrarily placed box (may extend outside the image), pad missing
    regions with `pad_value` (default black), then resize the result to `out_wh`.
    """
    x1, y1, x2, y2 = map(int, bbox)
    w_box, h_box = x2 - x1, y2 - y1          # dimensions of the *requested* crop
    
    # ---- 1. affine crop-with-padding in ONE call ---------------------------
    #
    #   [1 0 -x1]  translates image so that (x1,y1) moves to (0,0);
    #              warpAffine then grabs exactly (w_box, h_box) pixels.
    #
    M = np.float32([[1, 0, -x1],
                    [0, 1, -y1]])
    
    crop = cv2.warpAffine(img, M,
                          (w_box, h_box),               # (width, height)
                          flags=cv2.INTER_LINEAR,       # cheap since scale=1
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=pad_value)
    
    # ---- 2. resize to the target shape -------------------------------------
    crop = cv2.resize(crop, out_wh, interpolation=interp)
    return crop


def boxes_2_cs(boxes):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    w, h = x2-x1, y2-y1
    cx, cy = x1+w/2, y1+h/2
    size = np.stack([w, h]).max(axis=0)
    
    centers = np.stack([cx, cy], axis=1)
    scales = size / 200
    return centers, scales


def keypoints_from_heatmaps(heatmaps, center, scale, kernel=11, use_udp=True):
    """
    Extracts keypoint predictions from heatmaps and transforms them back to image coordinates.
    
    Args:
        heatmaps (np.ndarray): Shape [N, K, H, W]
        center (np.ndarray): Shape [N, 2]
        scale (np.ndarray): Shape [N, 2]
        kernel (int): Gaussian kernel size for UDP.
        use_udp (bool): Whether to use Unbiased Data Processing (UDP).
        
    Returns:
        tuple:
            preds (np.ndarray): Shape [N, K, 2]
            maxvals (np.ndarray): Shape [N, K, 1]
    """
    heatmaps = heatmaps.copy()
    N, K, H, W = heatmaps.shape
    
    # 1. Get integer peaks
    preds, maxvals = _get_max_preds(heatmaps)
    
    # 2. Refine with DARK/UDP
    preds = _post_dark_udp(preds, heatmaps, kernel=kernel)

    # 3. Transform back to image coordinates (Vectorized)
    preds = transform_preds(preds, center, scale, [W, H], use_udp=use_udp)

    return preds, maxvals


def _get_max_preds(heatmaps):
    """Get keypoint predictions from score maps."""
    N, K, _, W = heatmaps.shape
    heatmaps_reshaped = heatmaps.reshape((N, K, -1))
    idx = np.argmax(heatmaps_reshaped, 2).reshape((N, K, 1))
    maxvals = np.amax(heatmaps_reshaped, 2).reshape((N, K, 1))

    preds = np.tile(idx, (1, 1, 2)).astype(np.float32)
    preds[:, :, 0] = preds[:, :, 0] % W
    preds[:, :, 1] = preds[:, :, 1] // W

    preds = np.where(np.tile(maxvals, (1, 1, 2)) > 0.0, preds, -1)
    return preds, maxvals


def _post_dark_udp(coords, batch_heatmaps, kernel=3):
    """
    DARK post-processing (Distribution-Aware Coordinate Representation).
    Paper: Huang et al. The Devil is in the Details (CVPR 2020).
    """
    # Handle tensor inputs if necessary
    if not isinstance(batch_heatmaps, np.ndarray):
        batch_heatmaps = batch_heatmaps.cpu().numpy()
        
    B, K, H, W = batch_heatmaps.shape
    N = coords.shape[0]
    
    # Gaussian Blur (Required for UDP)
    # Note: We keep the loop as cv2.GaussianBlur does not support batches.
    for heatmaps in batch_heatmaps:
        for heatmap in heatmaps:
            cv2.GaussianBlur(heatmap, (kernel, kernel), 0, heatmap)
            
    np.clip(batch_heatmaps, 0.001, 50, batch_heatmaps)
    np.log(batch_heatmaps, batch_heatmaps)

    # Gradient computation using padded edges
    batch_heatmaps_pad = np.pad(
        batch_heatmaps, ((0, 0), (0, 0), (1, 1), (1, 1)),
        mode='edge').flatten()

    index = coords[..., 0] + 1 + (coords[..., 1] + 1) * (W + 2)
    index += (W + 2) * (H + 2) * np.arange(0, B * K).reshape(-1, K)
    index = index.astype(int).reshape(-1, 1)
    
    i_ = batch_heatmaps_pad[index]
    ix1 = batch_heatmaps_pad[index + 1]
    iy1 = batch_heatmaps_pad[index + W + 2]
    ix1y1 = batch_heatmaps_pad[index + W + 3]
    ix1_y1_ = batch_heatmaps_pad[index - W - 3]
    ix1_ = batch_heatmaps_pad[index - 1]
    iy1_ = batch_heatmaps_pad[index - 2 - W]

    dx = 0.5 * (ix1 - ix1_)
    dy = 0.5 * (iy1 - iy1_)
    derivative = np.concatenate([dx, dy], axis=1)
    derivative = derivative.reshape(N, K, 2, 1)
    
    dxx = ix1 - 2 * i_ + ix1_
    dyy = iy1 - 2 * i_ + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ + ix1_y1_)
    hessian = np.concatenate([dxx, dxy, dxy, dyy], axis=1)
    hessian = hessian.reshape(N, K, 2, 2)
    
    # Invert Hessian
    hessian = np.linalg.inv(hessian + np.finfo(np.float32).eps * np.eye(2))
    
    # Refine coordinates
    coords -= np.einsum('ijmn,ijnk->ijmk', hessian, derivative).squeeze()
    return coords


def transform_preds(coords, center, scale, output_size, use_udp=False):
    """
    Vectorized transformation of keypoints back to original image space.
    
    Args:
        coords (np.ndarray): [N, K, 2] or [K, 2]
        center (np.ndarray): [N, 2] or [2]
        scale (np.ndarray): [N, 2] or [2]
        output_size (list): [W, H]
        use_udp (bool): Whether UDP scaling was used.
    """
    # Ensure inputs are at least 2D for broadcasting (handle single sample case)
    if coords.ndim == 2:
        coords = coords[np.newaxis, ...]
        center = center[np.newaxis, ...]
        scale = scale[np.newaxis, ...]

    scale = scale * 200.0

    if use_udp:
        scale_x = scale[:, 0:1] / (output_size[0] - 1.0)
        scale_y = scale[:, 1:2] / (output_size[1] - 1.0)
    else:
        scale_x = scale[:, 0:1] / output_size[0]
        scale_y = scale[:, 1:2] / output_size[1]

    target_coords = np.ones_like(coords)
    # Broadcast subtraction and multiplication
    # coords: [N, K, 2]
    # scale_x/y: [N, 1]
    # center: [N, 2] -> split to [N, 1] for x and y
    
    target_coords[:, :, 0] = coords[:, :, 0] * scale_x + center[:, 0:1] - scale[:, 0:1] * 0.5
    target_coords[:, :, 1] = coords[:, :, 1] * scale_y + center[:, 1:2] - scale[:, 1:2] * 0.5

    return target_coords