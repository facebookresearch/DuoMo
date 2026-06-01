# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import glob
import json
import os
import pickle
import subprocess
from typing import Dict, List
from plyfile import PlyElement, PlyData
import numpy as np

import torch
from trimesh import Trimesh


def find_latest_ckpt(ckpt_dir: str) -> str:
    """Given the ckpt directory, find the latest checkpoint and return path"""
    ckpts = os.listdir(ckpt_dir)
    if len(ckpts) <= 0:
        return None
    ckpts.sort()
    ckpt = os.path.join(ckpt_dir, ckpts[-1])
    return ckpt


def update_list_in_dict(key: str, new_arr: List, data_map: Dict[str, List]) -> None:
    """Helper function to do inplace edits of dictionaries, add new_arr to key"""
    existing_arr = data_map.get(key, [])
    existing_arr.append(new_arr)
    data_map[key] = existing_arr


def format_and_move_data(
    dict_to_move: Dict[str, torch.Tensor], device: str, dtype: torch.dtype
) -> Dict[str, torch.Tensor]:
    """Move a dictionary of tensors to a device and return new dict"""
    for k, v in dict_to_move.items():
        if isinstance(v, torch.Tensor):
            dict_to_move[k] = dict_to_move[k].to(device=device, dtype=dtype)
    return dict_to_move


def load_pickle(filename: str) -> object:
    with open(filename, "rb") as f:
        return pickle.load(f)


def load_json(filename: str) -> object:
    with open(filename, "r") as f:
        return json.load(f)


def load_npy(filename: str, allow_pickle: bool = False) -> object:
    data = np.load(filename, allow_pickle=allow_pickle)
    if hasattr(data, "item") and data.size == 1:
        return data.item()
    else:
        return data


def load_txt(filename: str) -> List[str]:
    """read from .txt, creating new elements on white space"""
    with open(filename, "r") as f:
        lines = f.read().split()
    return lines


def load_ply(filename: str) -> object:
    import pyPlyMeshIO  # lazy load because dependency is not available on all machines

    v, f, _ = pyPlyMeshIO.loadplyvertnor(filename)
    return v, f


def save_obj(v: np.ndarray, f: np.ndarray, save_path: str) -> None:
    """Function to export mesh to obj file"""
    mesh = Trimesh(vertices=v, faces=f)
    if not os.path.exists(os.path.dirname(save_path)):
        print(f"[vis_utils] creating directory:{os.path.dirname(save_path)}")
        os.makedirs(os.path.dirname(save_path))
    with open(save_path, "w") as fw:
        mesh.export(fw, "obj")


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