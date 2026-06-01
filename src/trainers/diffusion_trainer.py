# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from logging import Logger
from typing import Dict, Tuple, List

import numpy as np
import joblib
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from collections import defaultdict
from torch.utils.data import DataLoader
from smplx import SMPLLayer as SMPL
from smplx import SMPLXLayer as SMPLX

from ..models import preprocessors as preprocessors
from .base_trainer import GenerativeTrainer
from ..utils.io import format_and_move_data
from ..utils.eval_utils import *
from ..models.converter import get_lod2smplx

from ..utils.system_paths import (
    LO6D_JOINT_PATH, 
    LO6D_FULL_BODY_PARTS_PATH,
    SMPLX_MODEL_DIR,
    SMPL_MODEL_DIR,
    SMPLX2SMPL,
    )


class MotionDiffusionTrainer(GenerativeTrainer):
    def __init__(
        self,
        model: nn.Module,
        train_dl: DataLoader,
        val_dl: DataLoader,
        preprocessor: nn.Module,
        cfg: OmegaConf,
        logger: Logger,
    ):
        super().__init__(model, train_dl, val_dl, preprocessor, cfg, logger)
        self.val_dataloader = self.val_dataloader.data_loader

        # diffusion parameters
        self._set_cfg_params(cfg)
        assert self.prediction_type in ["noise", "x0"]
        assert self.sampling_process in ["ddpm", "ddim"]

        # set the losses
        self._set_losses(cfg)

        # set up smpls
        self.body_parts = json.load(open(LO6D_FULL_BODY_PARTS_PATH))
        self.lod2joints = torch.load(LO6D_JOINT_PATH).to_dense().to(self.device)
        self.lod2smplx = get_lod2smplx(device=self.device)
        self.smplx = SMPLX(SMPLX_MODEL_DIR).to(self.device)
        self.smpl = SMPL(SMPL_MODEL_DIR).to(self.device)
        self.smplx2smpl = torch.tensor(joblib.load(SMPLX2SMPL)['matrix']).float().cuda()
        
        # set up validation
        self.best_performance = 1e6

    def _set_cfg_params(self, cfg: OmegaConf) -> None:
        """helper function to load all the diffusion parameters from the cfg
        Args:
            cfg: cfg for training to set the parameters
        """
        assert "kwargs" in cfg.model.process, "diffusion model needs kwargs"
        assert "solver_kwargs" in cfg.model.process, "diffusion needs solver_kwargs"

        # set up diffusion specific cfg args
        diffusion_kwargs = cfg.model.process.kwargs
        self.steps = diffusion_kwargs.get("diffusion_steps", 1000)
        # can be noise or x0
        self.prediction_type = diffusion_kwargs.get("prediction_type", "noise")

        # set up the diffusion solver (eval time) cfg args
        solver_kwargs = cfg.model.process.solver_kwargs
        # no cfg per default. 0.2 is a common value for cfg if used
        self.cfg_unconditional_ratio = solver_kwargs.get("cfg_unconditional_ratio", 0.0)
        # no cfg per default. 0.5-1.5 is a common value for cfg if used
        self.cfg_sampling_weight = solver_kwargs.get("cfg_sampling_weight", 0.0)
        # can be ddim or ddpm
        self.sampling_process = solver_kwargs.get("sampling_process", "ddim")
        self.ddim_sampling_steps = solver_kwargs.get("ddim_sampling_steps", 100)
        self.ddim_eta = solver_kwargs.get("ddim_eta", 0.0)

        # this one is for visualization
        self.output_dim = cfg.model.backbone.kwargs.get("output_dim", 128)

    def prepare_inputs_and_run_model(
        self,
        gt: torch.Tensor | List[torch.Tensor],
        data: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Specific single train step for diffusion model. Returns loss info."""
        assert self.prediction_type == "x0", "didnt implement the other types of losses"
        x0 = gt  # in diffusion lingo
        # diffuse the clean sample x0 and get the conditioning info
        xt, step, noise, model_inputs = self.model.module.prepare_inputs(
            x0,
            data,
            self.steps,
            self.cfg_unconditional_ratio,
        )

        # replace 50% with pure noise 
        est_mode_prob = self.cfg.trainer.estimation_mode
        if est_mode_prob > 1e-6:
            B, T = xt.shape[:2]
            estimation_mode = torch.rand(B) < est_mode_prob
            xt[estimation_mode] = noise[estimation_mode]  # terminal gaussian  #* 0 # zero noise
            step[estimation_mode] = self.steps

        # run the model
        pred = self.model(xt, step, **model_inputs)
        return pred

    def prepare_inputs_and_run_solver(
        self,
        gt: torch.Tensor,
        data: Dict[str, torch.Tensor],
        shape: Tuple[int,],
        zero_noise: bool = False,
        truncated_noise: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Specific single validation step for diffusion model. Returns loss info."""
        x0 = gt  # in diffusion lingo
        _, _, _, model_inputs = self.model.module.prepare_inputs(
            x0, data, self.steps, 0.0
        )
        if self.sampling_process == "ddpm":
            sample = self.model.module.ddpm(
                shape=shape,
                cfg_weight=self.cfg_sampling_weight,
                **model_inputs,
            )
        else:
            sample = self.model.module.ddim(
                shape=shape,
                steps=self.ddim_sampling_steps,
                eta=self.ddim_eta,
                cfg_weight=self.cfg_sampling_weight,
                zero_noise=zero_noise,
                truncated_noise=truncated_noise,
                **model_inputs,
            )
        return sample

    def _save_checkpoint(self, iteration: int, best: bool=False) -> None:
        """save the checkpoint to the artifacts directory"""
        if self.is_main_process:
            if best:
                filename = f"best.pt"
                torch.save(
                    {
                        "iteration": iteration,
                        "best_performance": self.best_performance,
                        "model_state_dict": self.model.module.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                    },
                    f"{self.artifacts_dir}/checkpoints/{filename}",
                )
            else:
                filename = f"iter-{iteration:07d}.pt"
                torch.save(
                    {
                        "iteration": iteration,
                        "model_state_dict": self.model.module.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                    },
                    f"{self.artifacts_dir}/checkpoints/{filename}",
                )

    @torch.no_grad()
    def _validate_and_log(self,):
        """ Validation """
        raise NotImplementedError()
    
    def _set_losses(self, cfg: OmegaConf) -> None:
        """ Specific Losses """
        raise NotImplementedError()

    def _get_mse_losses(
        self,
        pred: torch.Tensor | List[torch.Tensor],
        x0: torch.Tensor | List[torch.Tensor],
        data: Dict[str, torch.Tensor] = None,
        **kwargs,
    ):
        """ Compute Specific Losses """
        raise NotImplementedError()


class CamSpaceTrainer(MotionDiffusionTrainer):
    def __init__(
        self,
        model: nn.Module,
        train_dl: DataLoader,
        val_dl: DataLoader,
        preprocessor: nn.Module,
        cfg: OmegaConf,
        logger: Logger,
    ):
        super().__init__(model, train_dl, val_dl, preprocessor, cfg, logger)

    @torch.no_grad()
    def _validate_and_log(self,):
        """ Validation """
        self.model.eval()
        accumulator = defaultdict(list)

        for batch in self.val_dataloader:
            batch = format_and_move_data(
                batch, device=self.device, dtype=torch.float32
            )

            # -- GT
            valid = batch['valid'].reshape(-1) > 0
            gt_vert = batch['smpl_verts'].reshape(-1, 6890, 3).cuda()
            gt_j3d = batch['smpl_joints'].reshape(-1, 24, 3).cuda()
            cam_motion = batch['cam_motion'].reshape(-1, 3, 4).cuda()

            # -- Prediction
            n_batch, T = batch['lo6d_mesh2d'].shape[:2]
            model_inputs = self.model.module.model.prepare_cond(batch, T)

            sample = self.model.module.ddim(
                        shape=(n_batch,T, self.output_dim), 
                        steps=200, cfg_weight=0,
                        zero_noise=True,
                        **model_inputs,   
                    )
            
            sample = {'lo6d_mesh': sample[..., :-3],
                      'lo6d_transl': sample[..., -3:]}
            sample = self.preprocessor(sample, inverse=True)
            pred_lod6 = sample['lo6d_mesh'].view(-1, 595, 3)

            ### Convert to SMPLX
            pred_smplx = self.lod2smplx(pred_lod6, inference=True)

            grot, pose, betas, trans, lh, rh = pred_smplx
            smplx_verts = self.smplx(global_orient = grot.cuda(),
                                body_pose = pose.cuda(),
                                betas = betas.cuda(),
                                transl = trans.cuda()).vertices
            pred_vert = self.smplx2smpl @ smplx_verts
            pred_j3d = self.smpl.J_regressor @ pred_vert

            # -- Valid
            gt_vert = gt_vert[valid]
            gt_j3d = gt_j3d[valid]
            pred_vert = pred_vert[valid]
            pred_j3d = pred_j3d[valid]

            # -- Error
            m2mm = 1e3
            pred_j3d, gt_j3d, pred_vert, gt_vert = batch_align_by_pelvis(
                [pred_j3d, gt_j3d, pred_vert, gt_vert], pelvis_idxs=[1,2]
            )
            S1_hat = batch_compute_similarity_transform_torch(pred_j3d, gt_j3d)
            pa_mpjpe = torch.sqrt(((S1_hat - gt_j3d) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy() * m2mm
            mpjpe = torch.sqrt(((pred_j3d - gt_j3d) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy() * m2mm
            pve = torch.sqrt(((pred_vert - gt_vert) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy() * m2mm

            accumulator['pa_mpjpe'].append(pa_mpjpe)
            accumulator['mpjpe'].append(mpjpe)
            accumulator['pve'].append(pve)

        pa = np.concatenate(accumulator['pa_mpjpe']).mean()
        mpjpe = np.concatenate(accumulator['mpjpe']).mean()
        pve = np.concatenate(accumulator['pve']).mean()

        # log the results
        self.writer.add_scalar("pa_mpjpe", pa, self.iter)
        self.writer.add_scalar("mpjpe", mpjpe, self.iter)
        self.writer.add_scalar("pve", pve, self.iter)

        # checkpoint and log
        if mpjpe < self.best_performance:
            self.best_performance = mpjpe
            self._save_checkpoint(self.iter, best=True)

            log_path = f"{self.artifacts_dir}/best_log.txt"
            with open(log_path, "a") as f:
                line = f"Iter {self.iter:07d} | PA: {pa:.2f} | MPJPE: {mpjpe:.2f} | PVE: {pve:.2f}\n"
                f.write(line)

        return pa, mpjpe, pve
    
    def _set_losses(self, cfg: OmegaConf) -> None:
        """ Camera space loss """
        self.loss_weights = {
            'p3d_loss': cfg.trainer.get("loss_p3d_weight", 0.0),
            'lod_loss': cfg.trainer.get("loss_lod_weight", 0.0),
            'trans_loss': cfg.trainer.get("loss_trans_weight", 0.0),
            'joint_loss': cfg.trainer.get("loss_joint_weight", 0.0),
        }

    def _get_mse_losses(
        self,
        pred: torch.Tensor | List[torch.Tensor],
        x0: torch.Tensor | List[torch.Tensor],
        data: Dict[str, torch.Tensor] = None,
        **kwargs,
    ):
        """ Camera space loss """
        gt_lod, gt_trans = x0[..., :-3], x0[..., -3:]
        pred_lod, pred_trans = pred[..., :-3], pred[..., -3:]

        gt_lod = gt_lod.unflatten(-1, (-1, 3))
        gt_trans = gt_trans.unflatten(-1, (-1, 3))
        pred_lod = pred_lod.unflatten(-1, (-1, 3))
        pred_trans = pred_trans.unflatten(-1, (-1, 3))

        gt_p3d = gt_lod + gt_trans
        pred_p3d = pred_lod + pred_trans

        gt_joints = self.lod2joints @ gt_lod
        pred_joints = self.lod2joints @ pred_lod

        gt_joints = gt_joints - gt_joints[..., [12], :]
        pred_joints = pred_joints - pred_joints[..., [12], :]

        # loss dict
        loss_dict = {
            'p3d_loss': F.l1_loss(gt_p3d, pred_p3d),
            'lod_loss': F.l1_loss(gt_lod, pred_lod),
            'trans_loss': F.l1_loss(gt_trans, pred_trans),
            'joint_loss': F.l1_loss(gt_joints, pred_joints)
        }

        loss_dict = {k: loss_dict[k] * self.loss_weights[k] for k in loss_dict}

        total_loss = sum(loss_dict.values()) / len(loss_dict) 
        loss_dict.update({"total_loss": total_loss})

        return total_loss, loss_dict


class WorldSpaceTrainer(MotionDiffusionTrainer):
    def __init__(
        self,
        model: nn.Module,
        train_dl: DataLoader,
        val_dl: DataLoader,
        preprocessor: nn.Module,
        cfg: OmegaConf,
        logger: Logger,
    ):
        super().__init__(model, train_dl, val_dl, preprocessor, cfg, logger)
        # unnormalize z-scored variables
        self.normalize = self.preprocessor.preprocessors[-3]
        self.normalize = self.normalize.to(self.device)

    @torch.no_grad()
    def _validate_and_log(self,):
        """ Validation """
        self.model.eval()
        accumulator = defaultdict(list)

        ds = self.val_dataloader.dataset
        seqs = [k for k in ds.seq_mapper]

        # Preprocessors
        prep = self.preprocessor

        for i, seq in enumerate(seqs):
            seqdata = ds.get_sequence(i, gt_2d=False)

            # -- Sequence as one item in batch
            for k, v in seqdata.items():
                seqdata[k] = v.unsqueeze(0)

            # -- Camera motion
            cam_ext = seqdata['cam_ext'].cuda()
            R_cw = cam_ext[..., :3, :3]
            t_cw = cam_ext[..., :3, -1:]
            R_wc = R_cw.mT
            t_wc = - R_cw.mT @ t_cw

            # -- GT
            valid = seqdata['valid'].reshape(-1) > 0
            gt_vert = seqdata['smpl_verts'].cuda()
            gt_j3d = seqdata['smpl_joints'].cuda()
            gt_j3d_world = gt_j3d @ R_wc.mT + t_wc.mT
            gt_v3d_world = gt_vert @ R_wc.mT + t_wc.mT

            gt_j3d_world = gt_j3d_world.view(-1, 24, 3)
            gt_v3d_world = gt_v3d_world.view(-1, 6890, 3)

            # --- Prediction
            batch = {'cam_k': seqdata['cam_k'],
                    'cam_motion': seqdata['pred_cam_motion'],
                    'lo6d_mesh2d': seqdata['lo6d_mesh2d'],
                    'imgfeat': seqdata['imgfeat'],
                    'body_height': seqdata['body_height'],
                    'valid_frame': seqdata['valid']}
            
            batch = format_and_move_data(batch, device=self.device, dtype=torch.float32)
            batch = prep(batch)

            # World diffusion
            n_batch, T = batch['lo6d_mesh_lift'].shape[:2]
            model_inputs = self.model.module.model.prepare_cond(batch, T)
            sample = self.model.module.ddim(
                        shape=(n_batch,T, self.output_dim), 
                        steps=50, cfg_weight=0,
                        zero_noise=True,
                        **model_inputs,   
                    )
            
            sample = {'lo6d_mesh_1': sample[..., :-3],
                    'lo6d_vel_1': sample[..., -3:],
                    'lo6d_root_1': batch['lo6d_root_lift'],
                    'lo6d_mesh_lift': batch['lo6d_mesh_lift'],
                    'lo6d_vel_lift': batch['lo6d_vel_lift'],
                    'lo6d_root_lift': batch['lo6d_root_lift'],}
            sample = prep(sample, inverse=True)
            
            # pred_lod6_w = sample['lo6d_mesh_lift']  # world lifting results 
            pred_lod6_w = sample['lo6d_mesh_1']       # world diffusion results

            ### FFT on mesh motion
            pred_lod6_w = mesh_fft(pred_lod6_w)
            pred_lod6_w = pred_lod6_w.view(-1, 595, 3)

            ### Convert to SMPLX (world)
            rw = self.lod2joints @ pred_lod6_w
            rw = rw[:,[12]]
            pred_lod6_w = pred_lod6_w - rw

            pred_smplx = self.lod2smplx(pred_lod6_w.cuda(), inference=True, post_optimization=False)
            grot, pose, betas, trans, lh, rh = pred_smplx
            
            betas = betas.mean(dim=0, keepdim=True).repeat(len(grot), 1)

            smplx_verts = self.smplx(global_orient = grot.cuda(),
                                body_pose = pose.cuda(),
                                betas = betas.cuda(),
                                transl = trans.cuda()).vertices
            pred_vert_w = self.smplx2smpl @ smplx_verts
            pred_j3d_w = self.smpl.J_regressor @ pred_vert_w

            pred_vert_w += rw
            pred_j3d_w += rw
            pred_v3d_world = pred_vert_w
            pred_j3d_world = pred_j3d_w

            # root smoothing for validation
            # root = pred_j3d_world[:, 0].cpu()
            # root_smooth = torch.from_numpy(gaussian_filter(root, sigma=3, axes=0))
            # pred_j3d_world = pred_j3d_world + (root_smooth - root)[:, None].to(pred_j3d_world)
            # pred_v3d_world = pred_v3d_world + (root_smooth - root)[:, None].to(pred_v3d_world)

            # -- Valid
            gt_j3d_world = gt_j3d_world[valid]
            pred_j3d_world = pred_j3d_world[valid] 

            # -- Error: world space
            m2mm = 1e3
            chunk_length = 100
            w_mpjpe, wa_mpjpe = [], []
            for start in range(0, valid.sum() - chunk_length, chunk_length):
                end = start + chunk_length
                if start + 2 * chunk_length > valid.sum(): end = valid.sum() - 1
                
                target_j3d = gt_j3d_world[start:end].clone().cpu()
                pred_j3d = pred_j3d_world[start:end].clone().cpu()
                
                w_j3d = first_align_joints(target_j3d, pred_j3d)
                wa_j3d = global_align_joints(target_j3d, pred_j3d)
                
                w_jpe = compute_jpe(target_j3d, w_j3d)
                wa_jpe = compute_jpe(target_j3d, wa_j3d)
                w_mpjpe.append(w_jpe)
                wa_mpjpe.append(wa_jpe)

            w_mpjpe = np.concatenate(w_mpjpe) * m2mm
            wa_mpjpe = np.concatenate(wa_mpjpe) * m2mm  
            
            rte_align_all = compute_rte(gt_j3d_world[:,0].cpu(), pred_j3d_world[:,0].cpu()) * 1e2 
            jitter = compute_jitter(pred_j3d_world)
            foot_slide = compute_foot_sliding(gt_v3d_world, pred_v3d_world) * m2mm


            accumulator['wa_mpjpe'].append(wa_mpjpe)
            accumulator['w_mpjpe'].append(w_mpjpe)
            accumulator['rte'].append(rte_align_all)
            accumulator['jitter'].append(jitter)
            accumulator['foot_slide'].append(foot_slide)

        wa_mpjpe = np.concatenate(accumulator['wa_mpjpe']).mean()
        w_mpjpe = np.concatenate(accumulator['w_mpjpe']).mean()
        rte = np.concatenate(accumulator['rte']).mean()
        jitter = np.concatenate(accumulator['jitter']).mean()
        fs = np.concatenate(accumulator['foot_slide']).mean()

        # log the results
        self.writer.add_scalar("wa_mpjpe", wa_mpjpe, self.iter)
        self.writer.add_scalar("w_mpjpe", w_mpjpe, self.iter)
        self.writer.add_scalar("rte", rte, self.iter)
        self.writer.add_scalar("jitter", jitter, self.iter)
        self.writer.add_scalar("foot_slide", fs, self.iter)

        # checkpoint and log
        if wa_mpjpe < self.best_performance:
            self.best_performance = wa_mpjpe
            self._save_checkpoint(self.iter, best=True)

            log_path = f"{self.artifacts_dir}/best_log.txt"
            with open(log_path, "a") as f:
                line = f"Iter {self.iter:07d} | WA-MPJPE: {wa_mpjpe:.1f} | W-MPJPE: {w_mpjpe:.1f} | RET: {rte:.1f} | JITTER: {jitter:.1f} | FS: {fs:.1f}\n"
                f.write(line)

        # print(f"Iter {self.iter:07d} | WA-MPJPE: {wa_mpjpe:.1f} | W-MPJPE: {w_mpjpe:.1f} | RET: {rte:.1f} | JITTER: {jitter:.1f} | FS: {fs:.1f}\n")

        return wa_mpjpe, w_mpjpe, jitter
    
    def _set_losses(self, cfg: OmegaConf) -> None:
        """ World space loss """
        self.loss_weights = {
            # world coordinate
            'lod_w_loss': cfg.trainer.get("loss_lod_w_weight", 0.0),
            'vel_w_loss': cfg.trainer.get("loss_vel_w_weight", 0.0),
            'foot_w_loss': cfg.trainer.get("loss_foot_w_weight", 0.0),
        }

    def _get_mse_losses(
        self,
        pred: torch.Tensor | List[torch.Tensor],
        x0: torch.Tensor | List[torch.Tensor],
        data: Dict[str, torch.Tensor] = None,
        **kwargs,
    ):
        # world coordinate
        gt_lod_w, gt_vel_w = x0[..., :-3], x0[..., -3:]
        pred_lod_w, pred_vel_w = pred[..., :-3], pred[..., -3:]

        gt_lod_w = gt_lod_w.unflatten(-1, (-1, 3))
        gt_vel_w = gt_vel_w.unflatten(-1, (-1, 3))
        pred_lod_w = pred_lod_w.unflatten(-1, (-1, 3))
        pred_vel_w = pred_vel_w.unflatten(-1, (-1, 3))

        # foot contacts (world space)
        contact = torch.cat([data['left_foot_contact'] , 
                             data['right_foot_contact']], dim=-1)
        
        feet_idx = self.body_parts['foot_left_set'] \
                  + self.body_parts['foot_right_set']

        sample = {'lo6d_mesh_1': gt_lod_w,
                  'lo6d_vel_1': gt_vel_w}
        sample = self.normalize(sample, inverse=True)
        gt_lod = sample['lo6d_mesh_1']
        gt_vel = sample['lo6d_vel_1']

        sample = {'lo6d_mesh_1': pred_lod_w,
                  'lo6d_vel_1': pred_vel_w}
        sample = self.normalize(sample, inverse=True)
        pred_lod = sample['lo6d_mesh_1']
        pred_vel = sample['lo6d_vel_1']

        gt_feet = gt_lod[..., feet_idx, :]
        pred_feet = pred_lod[..., feet_idx, :]
        gt_feet_vel = gt_feet[:, 1:] - gt_feet[:, :-1] + gt_vel[:, 1:]
        pred_feet_vel = pred_feet[:, 1:] - pred_feet[:, :-1] + pred_vel[:, 1:]

        gt_contact_vel = gt_feet_vel[contact]
        pred_contact_vel = pred_feet_vel[contact]

        # loss dict
        loss_dict = {
            'lod_w_loss': F.l1_loss(gt_lod, pred_lod),
            'vel_w_loss': F.l1_loss(gt_vel, pred_vel),
            'foot_w_loss': F.l1_loss(gt_contact_vel, pred_contact_vel),
        }

        loss_dict = {k: loss_dict[k] * self.loss_weights[k] for k in loss_dict}

        total_loss = sum(loss_dict.values()) / len(loss_dict) 
        loss_dict.update({"total_loss": total_loss})

        return total_loss, loss_dict
    