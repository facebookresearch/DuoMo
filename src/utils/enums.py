# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from enum import Enum
import numpy as np

class AutoValueEnum(Enum):
    @property
    def v(self):
        return self.value


class DataType(AutoValueEnum):
    """list of different data types: distinction is in the rig type"""

    SMPLX = "smpl"
    SMIRK = "smirk"
    UE_FACE = "ue_face"
    PS_FACE = "ps_face"


class FeatName(AutoValueEnum):
    """list of possible features for all datasets"""

    # face features
    EXPRESSION = "expression"
    GAZE = "gaze"

    # body features
    BODY = "body"
    ROT = "orient"
    TRANS = "trans"
    SCALES = "scales"
    VERTICES = 'vertices'

    # coordinate transform
    CAM_K = 'cam_k'
    CAM_RT = 'cam_rt'
    CAM_EXT = 'cam_ext'
    FLOOR_RT = 'floor_rt'
    IMAGE_BOUND = 'img_bound'

    # body parts
    UPPER_BODY = "upper_body"
    LOWER_BODY = "lower_body"
    LEFT_HAND = "left_hand"
    RIGHT_HAND = "right_hand"
    FEET = "feet"

    # sparse mesh
    MESH = "mesh"
    SPARSE_MESH = "sparse_mesh"
    LO6D_MESH = "lo6d_mesh"
    LO6D_MESH2D = "lo6d_mesh2d"

    # modes of representation
    CANONICAL = "canonical"
    GLOBAL = "global"
    LATENT = "latent"

    # conditioning
    AUDIO = "audio"
    REFERENCE_BODY = "reference_body"

    # HMC/Encoder feaures
    HMC_LEFT_EYE_IMGS = "left_eye_imgs"
    HMC_RIGHT_EYE_IMGS = "right_eye_imgs"
    HMC_LEFT_MOUTH_IMGS = "left_mouth_imgs"
    HMC_RIGHT_MOUTH_IMGS = "right_mouth_imgs"
    HMC_LEFT_RIGHT_EYE_FEATURES = "left_right_eye_features"
    HMC_LEFT_RIGHT_MOUTH_FEATURES = "left_right_mouth_features"

    # misc
    MISSING = "missing"

    # meta data
    SUBJECT_ID = "subject_id"
    SEQUENCE_ID = "sequence_id"
    START_FRAME = "start_frame"
    LENGTH = "length"


TEMPORAL_FEATS = [
    # face features
    FeatName.EXPRESSION.v,
    FeatName.GAZE.v,
    # hmc features
    FeatName.HMC_LEFT_EYE_IMGS.v,
    FeatName.HMC_RIGHT_EYE_IMGS.v,
    FeatName.HMC_LEFT_MOUTH_IMGS.v,
    FeatName.HMC_RIGHT_MOUTH_IMGS.v,
    FeatName.HMC_LEFT_RIGHT_EYE_FEATURES.v,
    FeatName.HMC_LEFT_RIGHT_MOUTH_FEATURES.v,
    # body features
    FeatName.BODY.v,
    FeatName.ROT.v,
    FeatName.TRANS.v,
    FeatName.SCALES.v,
    FeatName.UPPER_BODY.v,
    FeatName.LOWER_BODY.v,
    FeatName.LEFT_HAND.v,
    FeatName.RIGHT_HAND.v,
    FeatName.FEET.v,
    FeatName.MESH.v,
    FeatName.SPARSE_MESH.v,
    # other modalities
    FeatName.AUDIO.v,
    # missing indicator
    FeatName.MISSING.v,
]


class ModelName(AutoValueEnum):
    """for clarity, creating an enum for all models supported"""

    # wdt-a
    WINDOWED_DIFFUSION_TRANSFORMER_AUDIO = "windowed_diffusion_transformer_audio"
    # wdt-nc
    WINDOWED_DIFFUSION_TRANSFORMER_NOCOND = "windowed_diffusion_transformer_nocond"
    WINDOWED_FLOW_TRANSFORMER_AUDIO = "windowed_flow_transformer_audio"
    WINDOWED_FLOW_TRANSFORMER_NOCOND = "windowed_flow_transformer_nocond"
    # mmdit-a
    MMDI_DIFFUSION_TRANSFORMER_AUDIO = "mmdi_diffusion_transformer_audio"
    # latent models
    VAE_CONV_NOCOND = "vae_conv_nocond"


def _generate_representation_names(base: str) -> np.array:
    return np.array(
        [
            base,
            f"{base}_{FeatName.LATENT.v}",
            f"{base}_{FeatName.CANONICAL.v}",
            f"{base}_{FeatName.CANONICAL.v}_{FeatName.LATENT.v}",
        ]
    )