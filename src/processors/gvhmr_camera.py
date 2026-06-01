# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
gvhrm_path = os.path.join(current_dir, "../../third_party/GVHMR") 
sys.path.insert(0, gvhrm_path)
from hmr4d.utils.geo.hmr_cam import create_camera_sensor
from hmr4d.dataset.pure_motion.cam_traj_utils import CameraAugmentorV11