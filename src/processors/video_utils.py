# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import cv2
import glob
import json
import shutil
import torch
import imageio
import subprocess
import numpy as np
from tqdm import tqdm
from pathlib import Path
from scipy.interpolate import make_interp_spline, interp1d
import tempfile

def get_video_lwh(video_path):
    cap = cv2.VideoCapture(video_path)
    
    # Fetch properties
    L = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    cap.release()
    return L, W, H

def est_video_camk(video_path):
    L, W, H = get_video_lwh(video_path)

    est_focal = np.max([W, H]) 
    est_cx, est_cy = W/2., H/2.

    cam_int = np.zeros([L, 3, 3])
    cam_int[:] = np.array([[est_focal, 0, est_cx],
                           [0, est_focal, est_cy],
                           [0, 0, 1]])
    cam_int = torch.from_numpy(cam_int).float()
    
    return cam_int


def resize_images(images_f, img_height):
    original_height = cv2.imread(images_f[0]).shape[0]
    if original_height == img_height:
        return 1.0
    
    # for f in tqdm(images_f, desc="Resizing images", disable=tqdm_disabled.get()):
    for f in images_f:
        img = cv2.imread(f)
        # ensure that height and width are multiples of 2
        new_height = img_height - img_height % 2
        new_width = int(img.shape[1] * new_height / img.shape[0])
        new_width = new_width - new_width % 2
        
        img = cv2.resize(img, (new_width, new_height))
        cv2.imwrite(f, img)
        
    return img_height / original_height


def make_video_from_image_list(image_list, output_path, framerate=30):
    """
    Create a video from a list of image paths using ffmpeg.
    
    Args:
        image_list (List[str]): List of full paths to image files.
        output_path (str): Path to save the output video (e.g. /path/to/video.mp4).
        framerate (int): Frame rate of the output video.
    """
    if not image_list:
        raise ValueError("Image list is empty!")

    # ffmpeg requires forward slashes and escaping for Windows
    image_list = [os.path.abspath(p).replace('\\', '/') for p in sorted(image_list)]
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        list_file = f.name
        for path in image_list:
            f.write(f"file '{path}'\n")

    try:
        cmd = [
            'ffmpeg',
            '-y',
            '-f', 'concat',
            '-safe', '0',
            '-r', str(framerate),
            '-i', list_file,
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            output_path
        ]
        subprocess.run(cmd, check=True)
    finally:
        os.remove(list_file)


def stream_video(f, length, output_path='video.mp4', output_fps=30, resize=1):
    ref = f(0)
    H, W, = ref.shape[:2]
    if resize > 1:
        H, W = int(H / resize), int(W / resize)

    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    video_writer = cv2.VideoWriter(output_path, fourcc, output_fps, (W, H))

    for i in tqdm(range(length)):
        video_frame = f(i)
        if resize > 1:
            video_frame = cv2.resize(video_frame, (W, H), interpolation=cv2.INTER_AREA)

        if video_frame.shape[0] % 2 != 0:
            video_frame = video_frame[:-1]

        if video_frame.shape[1] % 2 != 0:
            video_frame = video_frame[:, :-1]

        # Convert RGB to BGR for OpenCV
        video_frame_bgr = video_frame[:, :, ::-1]
        video_writer.write(video_frame_bgr)
    
    video_writer.release()


def imgdir2video(image_dir, output_path, fps=30, ext="jpg"):
    image_dir = Path(image_dir)
    output_path = str(output_path)

    image_paths = sorted(image_dir.glob(f"*.{ext}"))
    total_frames = len(image_paths)
    assert len(image_paths) > 0, f"No images found in {image_dir}"

    # Read first frame to get video size
    first = cv2.imread(image_paths[0])
    height, width = first.shape[:2]

    # 2. Setup Video Writer (ImageIO is often easier/cleaner than CV2)
    writer = imageio.get_writer(output_path, fps=30)
 
    # 3. Loop with Index
    print(f"Converting images to {output_path}...")
    for i in tqdm(range(total_frames)):
        frame = cv2.imread(image_paths[i])
        writer.append_data(frame[:,:,::-1])

    writer.close()


def frames2video_cv2(output_path='output.mp4', images=None, fps=30, rgb=True):
    if len(images) == 0:
        raise ValueError("No images provided")

    height, width, _ = images[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'avc1')  # Or use 'XVID' for .avi, *'mp4v'
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for img in tqdm(images):
        if rgb:
            img = img[..., ::-1]

        if img.shape[:2] != (height, width):
            raise ValueError("All images must have the same dimensions")
        writer.write(img)

    writer.release()
    # print(f"Video saved to {output_path}")


def video2frames(vidfile, save_folder=None, max_height=None, return_images=True, frame_skip=None, 
                 max_frames=None):
    """Convert input video to images with optional resizing and frame skipping."""
    if frame_skip is None:
        frame_skip = 1
    
    frames = []
    count = 0
    frame_index = 0
    
    cap = cv2.VideoCapture(vidfile)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_index += 1
            
            # Skip frames based on frame_skip parameter
            if frame_index % frame_skip != 0:
                continue
            
            # Process frame dimensions and resize if needed
            processed_frame = _process_frame_dimensions(frame, max_height)
            
            # Store or save the processed frame
            if return_images:
                # Convert BGR to RGB for return
                frames.append(processed_frame[..., ::-1])
            else:
                os.makedirs(save_folder, exist_ok=True)
                cv2.imwrite(f'{save_folder}/{count:06d}.jpg', processed_frame)
            
            count += 1

            if max_frames is not None and count >= max_frames:
                break
            
    finally:
        cap.release()
    
    return np.array(frames)


def _process_frame_dimensions(frame, max_height=None):
    """Process frame dimensions to ensure even width/height and apply max_height constraint."""
    height, width = frame.shape[:2]
    
    # Ensure dimensions are even (divisible by 2)
    adjusted_width = width + (width % 2)
    adjusted_height = height + (height % 2)
    
    # Apply max_height constraint if specified
    if max_height is not None and adjusted_height > max_height:
        # Ensure max_height is even
        target_height = max_height - (max_height % 2)
        # Calculate proportional width and ensure it's even
        target_width = int(adjusted_width * target_height / adjusted_height)
        target_width = target_width - (target_width % 2)
        
        adjusted_width, adjusted_height = target_width, target_height
    
    # Resize frame if dimensions changed
    if adjusted_width != width or adjusted_height != height:
        return cv2.resize(frame, (adjusted_width, adjusted_height), interpolation=cv2.INTER_CUBIC)
    
    return frame