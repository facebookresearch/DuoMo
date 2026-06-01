# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import cv2
import numpy as np
import torch
from tqdm import tqdm
from plyfile import PlyData, PlyElement
from matplotlib.colors import Normalize
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries
from skimage.morphology import dilation, disk 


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


def draw_2d_mesh(image, points, faces, point_color=(0, 255, 0), edge_color=(0, 240, 0), radius=2, thickness=1):
    """
    Draw 2D mesh from arbitrary polygon faces projected onto an image.

    Args:
        image (np.ndarray): Input image (H, W, 3).
        points (np.ndarray): (N, 2) array of 2D vertex coordinates.
        faces (List[List[int]] or np.ndarray): Each element is a list of vertex indices (length 3, 4, etc).
    """
    img = image.copy()

    # Draw edges for each face
    for face in faces:
        n = len(face)
        for i in range(n):
            a, b = face[i], face[(i + 1) % n]
            pt1 = tuple(points[a].astype(int))
            pt2 = tuple(points[b].astype(int))
            cv2.line(img, pt1, pt2, edge_color, thickness, lineType=cv2.LINE_AA)

    # Draw vertex points
    for pt in points:
        pt = tuple(pt.astype(int))
        cv2.circle(img, pt, radius, point_color, -1)

    return img


def draw_2d_meshv2(image, keypoints, faces, conf_thresh=0.1, 
                   point_color=(0, 255, 0), edge_color=(0, 240, 0), 
                   radius=2, thickness=1):
    """
    Draw 2D mesh from arbitrary polygon faces projected onto an image.

    Args:
        image (np.ndarray): Input image (H, W, 3).
        points (np.ndarray): (N, 2) array of 2D vertex coordinates.
        faces (List[List[int]] or np.ndarray): Each element is a list of vertex indices (length 3, 4, etc).
    """
    img = image.copy()
    points = keypoints[:, :2]
    conf = keypoints[:, 2]
    valid = conf > conf_thresh

    # Draw edges for each face
    for face in faces:
        n = len(face)
        for i in range(n):
            a, b = face[i], face[(i + 1) % n]
            if valid[a] and valid[b]:
                pt1 = tuple(points[a].astype(int))
                pt2 = tuple(points[b].astype(int))
                cv2.line(img, pt1, pt2, edge_color, thickness, lineType=cv2.LINE_AA)

    # Draw vertex points
    for i, pt in enumerate(points):
        if valid[i]:
            pt = tuple(pt.astype(int))
            cv2.circle(img, pt, radius, point_color, -1)

    return img


def draw_2d_mesh_with_conf(image, keypoints, faces, conf_thresh=0.1,
                           point_color=(0, 255, 0), edge_color=(0, 240, 0),
                           radius=2, thickness=1):
    """
    Draw 2D mesh from 2D keypoints and triangle faces, masking by confidence.

    Args:
        image (np.ndarray): Image of shape (H, W, 3).
        keypoints (np.ndarray): (N, 3) array of (x, y, conf).
        faces (np.ndarray): (M, 3) array of triangle indices.
        conf_thresh (float): Threshold to consider a vertex as valid.
    """
    img = image.copy()
    points = keypoints[:, :2]
    conf = keypoints[:, 2]

    # Boolean mask of valid vertices
    valid = conf > conf_thresh

    # Draw triangle edges only if all 3 vertices are valid
    for tri in faces:
        if np.all(valid[tri]):
            for a, b in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]:
                pt1 = tuple(points[a].astype(int))
                pt2 = tuple(points[b].astype(int))
                cv2.line(img, pt1, pt2, edge_color, thickness, lineType=cv2.LINE_AA)

    # Draw valid vertex points
    for i, pt in enumerate(points):
        if valid[i]:
            cv2.circle(img, tuple(pt.astype(int)), radius, point_color, -1)

    return img


def draw_kpts(img, kpts, r=5, thickness=5, color=(255,0,0), confidence=1e-6):
    if isinstance(img, np.ndarray):
        img = img.copy().astype(np.uint8)
    if isinstance(img, torch.Tensor):
        img = img.numpy()
        img = img.copy().astype(np.uint8)
        
    for kpt in kpts:
        if len(kpt)>2:
            x, y, c = kpt
        else:
            x, y = kpt
            c = 1

        if c >= confidence:
            cv2.circle(img, (int(x), int(y)), r, color, thickness)

    return img

def draw_boxes(img, boxes, thickness=5, color=(0,255,0), numbered=False):
    img_box = img.copy()
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box[:4]
        img_box = cv2.rectangle(img_box, (int(x1),int(y1)), (int(x2),int(y2)), 
                                color, thickness)
        
        if numbered:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.5
            img_box = cv2.putText(img_box, f'{i}', [int(x1),int(y1)-5], font, font_scale, 
                                  color=(255,0,0), thickness=thickness+2)
    return img_box

def draw_masks(img, masks):
    a = 0.6
    colors = [[30, 255, 80], [30, 144, 255], [80, 80, 80]]
    img_msk = img.copy()

    for i, msk in enumerate(masks):
        try:
            color = colors[i]
        except Exception:
            color = colors[-1]

        msking = np.zeros_like(img_msk)
        msking[:,:] = color
        img_msk[msk] = (img_msk[msk] * (1-a) + msking[msk] * a)
        img_msk = img_msk.astype(np.uint8)

        boundary = find_boundaries(msk, mode='thick')[...,0] 
        boundary = dilation(boundary, disk(1.8))
        img_msk[boundary] = np.ones(3) * 80
       
    return img_msk

def save_ply(vert, face=None, color=None, filename='file.ply'):

    # Colors
    if color is None:
        vtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    else:
        vtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        vert = np.concatenate([vert, color], axis=-1)

    # Vertices
    if isinstance(vert, np.ndarray):
        vert = vert.tolist()
    vert = [tuple(v) for v in vert]
    vert = np.array(vert, dtype=vtype)
    vert = PlyElement.describe(vert, 'vertex')

    # Faces
    if face is not None:
        if isinstance(face, np.ndarray):
            face = face.tolist()
        face = [(face[i], 255, 255, 255) for i in range(len(face))]
        face = np.array(face, dtype=[('vertex_indices', 'i4', (3,)),
                                     ('red', 'u1'),
                                     ('green', 'u1'),
                                     ('blue', 'u1')])
        face = PlyElement.describe(face, 'face')
    
    # Save
    if face is not None:
        with open(filename, 'wb') as f:
            PlyData([vert, face]).write(f)
    else:
        with open(filename, 'wb') as f:
            PlyData([vert]).write(f)


def read_ply(plyfile):
    plydata = PlyData.read(plyfile)
    v = plydata['vertex'].data
    v = [list(i) for i in v]
    v = np.array(v)
    f = plydata['face'].data
    f = [list(i) for i in f]
    f = np.array(f).squeeze()
    return v, f