# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import socket
from pathlib import Path

# Anchor the path securely
_CURRENT_FILE = Path(__file__).resolve()
SRC_ROOT = _CURRENT_FILE.parents[1]       # points to .../project_root/src
PROJECT_ROOT = SRC_ROOT.parent            # points to .../project_root

ASSETS_DIR = SRC_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = str(PROJECT_ROOT / "data/checkpoints")
THIRD_PARTY_DIR = str(PROJECT_ROOT / "data/third_party")

# Edit this to point to your path
username = 'yufuwang'
DATA_BASE_PATH = f"/home/{username}/datasets"
ARTIFACTS_BASE_PATH = f"/home/{username}/experiments"

# For smpl
SMPL_MODEL_DIR = str(PROJECT_ROOT / "data/body_models/smpl")
SMPLX_MODEL_DIR = str(PROJECT_ROOT / "data/body_models/smplx")
SMPLX2SMPL = str(PROJECT_ROOT / "data/body_models/smplx2smpl.pkl")

# For lod6
LO6D_MESH = str(ASSETS_DIR / "lod6.pkl")
LO6D_STATS_PATH = str(ASSETS_DIR / "lod6_stats.pt")
LO6D_FULL_BODY_PARTS_PATH = str(ASSETS_DIR / "lod6_part.json") # new
LO6D_JOINT_PATH = str(ASSETS_DIR / "lod6_to_joints.pt")
SMPLX_TO_LO6D = str(ASSETS_DIR / "smplx_to_lod6.pkl")
SMPL_TO_LO6D = str(ASSETS_DIR / "smpl_to_lod6.pkl")