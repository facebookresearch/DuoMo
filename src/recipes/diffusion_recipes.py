# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from . import recipe
from .base_recipes import BaseModelRecipe
from ..models import preprocessors as preprocessors
from ..utils.enums import FeatName
from ..utils.system_paths import ARTIFACTS_BASE_PATH, DATA_BASE_PATH, CHECKPOINT_DIR, DATA_DIR


@recipe
class CamSpaceTrainer(BaseModelRecipe):
    """Diffusion model training on the raw sparse mesh"""

    def default_config(self):
        sparse_mesh = False
        lo6d_mesh = True
        seq_len = 120
        wd_len = 120

        train_data_args = {
            "amass": {
                "ann_path": f'{DATA_BASE_PATH}/GVHMR/AMASS/hmr4d_support/smplxpose_v2.pth',
                "data_dir": f'{DATA_BASE_PATH}/GVHMR/AMASS/labels_lod6',
                "seq_len": seq_len,
            },
            "bedlam": {
                'root': f'{DATA_BASE_PATH}/GVHMR/BEDLAM/hmr4d_support',
                "data_dir": f'{DATA_BASE_PATH}/GVHMR/BEDLAM/labels_lod6',
                "seq_len": seq_len,
            },
            "3dpw": {
                'root': f'{DATA_BASE_PATH}/GVHMR/3DPW/hmr4d_support',
                "data_dir": f'{DATA_BASE_PATH}/GVHMR/3DPW/labels_lod6',
                "seq_len": seq_len,
            },
        }
        
        val_data_args = {
            "ann_path": f"{DATA_DIR}/processed/EMDB/emdb_lod_labels.npz",
            "feat_dir": f"{DATA_DIR}/processed/EMDB",
            "seq_len": seq_len,
        }

        num_layers = 8
        d_model = 512
        backbone_args = {
            "kwargs": {
                "operating_features_kwargs": [
                    {
                        "input_dim": 595 * 3 + 3,
                    },
                ],
                "input_dim": 595*3 + 3 + 512, # [noise, condition]
                "d_model": d_model,
                "hidden_dim": d_model * 4,  # usually d_model * 4,
                "output_dim": 595*3 + 3,
                "output_per_layer": [595*3, 3],
                "heads": num_layers,
                "window_per_layer": [[wd_len, wd_len],] * num_layers,
                "dropout": 0.0,
            }
        }

        cond_args = {
            "module_name": "models.modules.input_wrapper.VideoFeatureEncoderWrapper",
            "kwargs": {
                "handle": "concat",
                "num_fourier_freq": 3,
                "pos_embed_dim": 16,
                "latent_dim": 512,
                "cam_latent_dim": 64,
            },
        }

        height_args = {
            "module_name": "models.modules.input_wrapper.HeightEncoderWrapper",
            "kwargs": {
                "handle": "concat",
                "num_fourier_freq": 3,
                "fourier_dim": 16,
                "latent_dim": 512,
            },
        }

        process_args = {
            "kwargs": {
                "zero_terminal_snr": True,
                "schedule": "cosine",
                "diffusion_steps": 1000,
                "prediction_type": "x0",
                "forcing": False,
            },
            "solver_kwargs": {
                "sampling_process": "ddim",
                "ddim_sampling_steps": 100,
                "ddim_eta": 0.0,
                "cfg_unconditional_ratio": 0.0,
                "cfg_sampling_weight": 1e-6,
            },
        }

        return {
            "artifacts_dir": f"{ARTIFACTS_BASE_PATH}/diff_SM_4D",
            "seed": 42,
            "data": {
                "num_workers": 0,
                "batch_size": 32,
                "module_name": "",
                "dataset": ["amass", 'bedlam', '3dpw'],
                "dataset_ratio": [0.40, 0.40, 0.20],
                "train_kwargs": train_data_args,
                "val_kwargs": val_data_args,
            },
            "trainer": {
                "module_name": "trainers.diffusion_trainer.CamSpaceTrainer",
                "ddp": False,
                "learning_rate": 1e-4,
                "weight_decay": 0.01,
                "num_iterations": 500_000,
                "warmup_steps": 1000,
                "val_frequency": 5000,
                "save_frequency": 1_000_000,
                "loss_fn": "l1",
                "loss_p3d_weight": 1.0,
                "loss_lod_weight": 10.0,
                "loss_trans_weight": 10.0,
                "loss_joint_weight": 10.0,
                "device": "cuda",
                "operating_features": [FeatName.LO6D_MESH.v, 'lo6d_transl'],
                "estimation_mode": 0.5,
            },
            "model": {
                # [1] define backbone, name and kwargs
                "backbone_module_name": "models.modules.transformer.WindowedTransformer",  # noqa
                "backbone": backbone_args,
                # [2] define input wrapper conditioning info, names and kwargs
                "conditions": {
                    "time_aligned_conditioning": {FeatName.TRANS.v: cond_args},
                    "static_conditioning": {'body_height': height_args},
                    "version": "naive",
                },
                # [3] define model "process", name and kwargs
                "process_module_name": "models.processes.diffusion.DiffusionProcess",
                "process": process_args,
            },
            "samples": 1,  # we use zero-noise for validation
            "preprocessors": {
                # format to preprocess the poses if we want sparse meshes
                "n": 500,
                "stats_on_sequence": True,
                # format to preprocess the poses if we want sparse meshes
                "sparse_mesh": sparse_mesh,
                "lo6d_mesh": lo6d_mesh,
                "augmentation": 0.5,
            },
        }


    def define_preprocessors(self):
        cfg = self.cfg.preprocessors
        return preprocessors.PreprocessorChain(
            preprocessors.CamTranformMeshes(),
            preprocessors.ProjectMeshes(),
            preprocessors.AugDropPart(
                augmentation=cfg["augmentation"]
            ),
            preprocessors.AugDropHeight(),
            preprocessors.CenterMeshes(),
            preprocessors.LOD6GlobalNormalizer(),
            preprocessors.FlattenMeshes(),
        )


@recipe
class WorldSpaceTrainer(BaseModelRecipe):
    """Diffusion model training on the raw sparse mesh"""

    def default_config(self):
        sparse_mesh = False
        lo6d_mesh = True
        seq_len = 120
        wd_len = 120

        train_data_args = {
            "amass": {
                "ann_path": f'{DATA_BASE_PATH}/GVHMR/AMASS/hmr4d_support/smplxpose_v2.pth',
                "data_dir": f'{DATA_BASE_PATH}/GVHMR/AMASS/labels_lod6',
                "seq_len": seq_len,
            },
            "bedlam": {
                'root': f'{DATA_BASE_PATH}/GVHMR/BEDLAM/hmr4d_support',
                "data_dir": f'{DATA_BASE_PATH}/GVHMR/BEDLAM/labels_lod6',
                "seq_len": seq_len,
            },
            "3dpw": {
                'root': f'{DATA_BASE_PATH}/GVHMR/3DPW/hmr4d_support',
                "data_dir": f'{DATA_BASE_PATH}/GVHMR/3DPW/labels_lod6',
                "seq_len": seq_len,
            },
        }

        val_data_args = {
            "ann_path": f"{DATA_DIR}/processed/EMDB/emdb2_lod_labels.npz",
            "feat_dir": f"{DATA_DIR}/processed/EMDB",
        }

        num_layers = 8
        d_model = 512
        backbone_args = {
            "kwargs": {
                "operating_features_kwargs": [
                    {
                        "input_dim": 595*3 + 3,
                    },
                ],
                "input_dim": 595*3 + 3 + 512 + 32, # [noise, condition]
                "d_model": d_model,
                "hidden_dim": d_model * 4,
                "output_dim": 595*3 + 3,
                "output_per_layer": [595*3, 3],
                "heads": num_layers,
                "window_per_layer": [[wd_len, wd_len],] * num_layers,
                "dropout": 0.0,
            }
        }

        cond_args = {
            "module_name": "models.modules.input_wrapper.SparseMeshEncoderWrapper",
            "kwargs": {
                "handle": "concat",
                "num_fourier_freq": 3,
                "latent_dim": 512,
                "vel_latent_dim": 32,
            },
        }

        process_args = {
            "kwargs": {
                "zero_terminal_snr": True,
                "schedule": "cosine",
                "diffusion_steps": 1000,
                "prediction_type": "x0",
                "forcing": False,
            },
            "solver_kwargs": {
                "sampling_process": "ddim",
                "ddim_sampling_steps": 100,
                "ddim_eta": 0.0,
                "cfg_unconditional_ratio": 0.0,
                "cfg_sampling_weight": 1e-6,
            },
        }

        return {
            "artifacts_dir": f"{ARTIFACTS_BASE_PATH}/diff_SM_4D",
            "seed": 42,
            "data": {
                "num_workers": 0,
                "batch_size": 32,
                "module_name": "",
                "dataset": ["amass", 'bedlam'],
                "dataset_ratio": [0.50, 0.50],
                "train_kwargs": train_data_args,
                "val_kwargs": val_data_args,
            },
            "trainer": {
                "module_name": "trainers.diffusion_trainer.WorldSpaceTrainer",
                "ddp": False,
                "learning_rate": 1e-4,
                "weight_decay": 0.01,
                "num_iterations": 500_000,
                "warmup_steps": 1000,
                "val_frequency": 5000,
                "save_frequency": 1_000_000,
                "loss_fn": "l1",
                "loss_lod_w_weight": 40.0,
                "loss_vel_w_weight": 1000.0,
                "loss_foot_w_weight": 40.0,
                "device": "cuda",
                "operating_features": ["lo6d_mesh_1", 'lo6d_vel_1'], # wrt to 1st frame
                "estimation_mode": 0.5,
            },
            "model": {
                # [1] define backbone, name and kwargs
                "backbone_module_name": "models.modules.transformer.WindowedTransformer",  # noqa
                "backbone": backbone_args,
                # [2] define input wrapper conditioning info, names and kwargs
                "conditions": {
                    "time_aligned_conditioning": {FeatName.TRANS.v: cond_args},
                    "version": "naive",
                },
                # [3] define model "process", name and kwargs
                "process_module_name": "models.processes.diffusion.DiffusionProcess",
                "process": process_args,
            },
            "samples": 1,  # we use zero-noise for validation
            "preprocessors": {
                # format to preprocess the poses if we want sparse meshes
                "n": 500,
                "stats_on_sequence": True,
                # format to preprocess the poses if we want sparse meshes
                "sparse_mesh": sparse_mesh,
                "lo6d_mesh": lo6d_mesh,
                "augmentation": 0.5,
                "vel_std": 0.01,
                "mask_prob": 0.25,
                "max_len": 0.5,
            },
        }


    def define_preprocessors(self):
        cfg = self.cfg.preprocessors
        return preprocessors.PreprocessorChain(
            preprocessors.CamTranformMeshes(),
            preprocessors.WorldTransformMeshes(),
            preprocessors.DetectFootContact(),
            preprocessors.ProjectMeshes(
                not_use_proj=['bedlam'],
            ),
            preprocessors.AugDropPart(
                augmentation=cfg["augmentation"],
                not_use_aug=['bedlam'],
                segment_masking=False,
            ),

            preprocessors.CenterMeshes(),
            preprocessors.LOD6GlobalNormalizer(),
            preprocessors.FlattenMeshes(),

            preprocessors.MMD_lift(f'{CHECKPOINT_DIR}/duomo_cam'),
            preprocessors.AugWorldMotion(),
            preprocessors.WorldCenterMeshes(),
            preprocessors.LOD6WorldNormalizer(
                vel_std=cfg["vel_std"]
            ),
            preprocessors.WorldFlattenMeshes(),
            preprocessors.AugDropFrames(
                aug_prob=cfg["mask_prob"],
                max_len=cfg["max_len"],
            ),
        )
        