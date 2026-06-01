# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import joblib
import json
import numpy as np
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from src.utils.rotation_conversions import rotation_6d_to_matrix, axis_angle_to_matrix, matrix_to_axis_angle

from smplx import SMPLXLayer as SMPLX
from .vertex2pose import procrustes, FeedForward
from src.utils.system_paths import LO6D_FULL_BODY_PARTS_PATH, SMPLX_MODEL_DIR, SMPLX_TO_LO6D


class LOD2SMPLX(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 1024,
    ):
        super().__init__()
        neck_idx = json.load(open(LO6D_FULL_BODY_PARTS_PATH))['neck_set']
        head_idx = json.load(open(LO6D_FULL_BODY_PARTS_PATH))['head']
        head_idx = [x for x in head_idx if x not in neck_idx]

        smplx = SMPLX(model_path=SMPLX_MODEL_DIR)
        smplx2lod6 = joblib.load(SMPLX_TO_LO6D).to_dense()

        model_path= f'{SMPLX_MODEL_DIR}/SMPLX_NEUTRAL.npz'
        smplx_data = dict(np.load(model_path, allow_pickle=True))
        lh_mean = smplx_data['hands_meanl'].reshape(-1,3)
        rh_mean = smplx_data['hands_meanr'].reshape(-1,3)
        self.lh_mean = axis_angle_to_matrix(torch.tensor(lh_mean))
        self.rh_mean = axis_angle_to_matrix(torch.tensor(rh_mean))

        canonical_smplx = smplx().vertices
        canonical_lod6 = smplx2lod6 @ canonical_smplx
        canonical_head = canonical_lod6[:, head_idx]

        self.register_buffer("head_idx", torch.LongTensor(head_idx))
        self.register_buffer("smplx2lod6", smplx2lod6)
        self.register_buffer("canonical_head", canonical_head)

        self.smplx = smplx
        self.mod1 = FeedForward(595 * 3, 136, hidden_dim=hidden_dim)
        self.mod2 = FeedForward(595 * 3, 136, hidden_dim=hidden_dim)
        self.mod3 = FeedForward(595 * 3, 136, hidden_dim=hidden_dim)


    @staticmethod
    def _procrustes(x: torch.Tensor, y: torch.Tensor):
        return procrustes(x, y)
    
    def _skinning(self, predicted_pose):
        betas = predicted_pose[:, 21*6:].reshape(-1,10)
        pose = predicted_pose[:, :21*6].reshape(-1,21,6)
        pose = rotation_6d_to_matrix(pose)
        predicted_mesh = self.smplx(body_pose=pose, betas=betas).vertices
        predicted_mesh = self.smplx2lod6 @ predicted_mesh
        return predicted_mesh

    def _compute_residual_mesh(self, predicted_pose, reference_mesh):
        predicted_mesh = self._skinning(predicted_pose)
        predicted_mesh_head = predicted_mesh[:, self.head_idx]
        reference_mesh_head = reference_mesh[:, self.head_idx]
        R, t = self._procrustes(predicted_mesh_head, reference_mesh_head)

        predicted_mesh = torch.einsum('bij, bvj -> bvi', R, predicted_mesh) + t[:, None, :]
        residual_mesh = reference_mesh - predicted_mesh
        return residual_mesh
    
    
    def forward(self, input_mesh: torch.Tensor, inference: bool=False, post_optimization: bool=False):
        """
        Args:
            input_mesh: B x V x 3
        """
        # align to a canonical headpose and center
        with torch.no_grad():
            input_head = input_mesh[:, self.head_idx]
            R, t = self._procrustes(input_head, self.canonical_head)
            mesh = torch.einsum('bij, bvj -> bvi', R, input_mesh) + t[:, None, :]
            reference_mesh = mesh - mesh.mean(dim=-2, keepdim=True)

        # initial prediction
        predicted_pose1 = self.mod1(reference_mesh.detach().flatten(-2, -1))
        with torch.no_grad():
            residual_mesh1 = self._compute_residual_mesh(predicted_pose1, reference_mesh)

        # refine first time
        predicted_pose2 = self.mod2(residual_mesh1.detach().flatten(-2, -1))
        predicted_pose2 = predicted_pose2 + predicted_pose1
        with torch.no_grad():
            residual_mesh2 = self._compute_residual_mesh(predicted_pose2, reference_mesh)

        # refine second time
        predicted_pose3 = self.mod3(residual_mesh2.detach().flatten(-2, -1))
        predicted_pose3 = predicted_pose3 + predicted_pose2

        # Training output
        if inference == False:
            return predicted_pose1, predicted_pose2, predicted_pose3

        # Inference output
        predicted_pose3 = predicted_pose3.detach()
        
        with torch.no_grad():
            pred_mesh = self._skinning(predicted_pose3)
            R, t = self._procrustes(pred_mesh, input_mesh)
            grot, pose, betas, transl = self.convert_to_smplx(predicted_pose3, R, t)

            lh = self.lh_mean.expand(len(grot), -1, -1, -1).clone().to(grot)
            rh = self.rh_mean.expand(len(grot), -1, -1, -1).clone().to(grot)
            
        if post_optimization:
            grot, pose, betas, transl, lh, rh = self.run_optimization(input_mesh,
                                                                    grot, pose, betas, transl,
                                                                    lh, rh)

        return grot, pose, betas, transl, lh, rh

            
    def convert_to_smplx(self, pred, R, t):
        pred_betas = pred[:, -10:]
        pred_pose = pred[:, :-10]
        pred_pose = rotation_6d_to_matrix(pred_pose.reshape(-1, 21, 6))

        pred_smplx = self.smplx(body_pose = pred_pose,
                                betas = pred_betas)
        pred_root = pred_smplx.joints[:, 0]
        t = t + torch.einsum('bij, bj->bi', R, pred_root) - pred_root

        return R, pred_pose, pred_betas, t
    

    def run_optimization(self, target, grot, pose, betas, trans, 
                         lh, rh, batch_size=500):
       
        for i in range(0, len(target), batch_size):
            grot_, pose_, betas_, trans_, lh_, rh_ = self.optimization(target[i:i+batch_size],
                                                                    grot[i:i+batch_size],
                                                                    pose[i:i+batch_size],
                                                                    betas[i:i+batch_size],
                                                                    trans[i:i+batch_size],
                                                                    lh[i:i+batch_size],
                                                                    rh[i:i+batch_size])
            grot[i:i+batch_size] = grot_
            pose[i:i+batch_size] = pose_
            betas[i:i+batch_size] = betas_
            trans[i:i+batch_size] = trans_
            lh[i:i+batch_size] = lh_
            rh[i:i+batch_size] = rh_

        return grot, pose, betas, trans, lh, rh
    

    def optimization(self, target, grot, pose, betas, trans, lh, rh, iters=200):
        target = target.clone().cuda()
        grot = grot.clone().cuda()
        pose = pose.clone().cuda()
        betas = betas.clone().cuda()
        trans = trans.clone().cuda()
        lh = lh.clone().cuda()
        rh = rh.clone().cuda()

        grot = matrix_to_axis_angle(grot)
        pose = matrix_to_axis_angle(pose)
        lh = matrix_to_axis_angle(lh)
        rh = matrix_to_axis_angle(rh)

        grot.requires_grad = True
        pose.requires_grad = True
        betas.requires_grad = True
        trans.requires_grad = True
        lh.requires_grad = True
        rh.requires_grad = True

        smplx2lod = self.smplx2lod6
        optimizer = torch.optim.AdamW(params=[grot, pose, betas, trans, lh, rh], lr=1e-2)

        # Create the scheduler
        def lr_lambda(step):
            duration = 20
            if step < duration:
                return step / duration  
            return 1.0

        scheduler = LambdaLR(optimizer, lr_lambda)

        losses = []
        for i in range(iters):
            grot_mat = axis_angle_to_matrix(grot)
            pose_mat = axis_angle_to_matrix(pose)
            lh_mat = axis_angle_to_matrix(lh)
            rh_mat = axis_angle_to_matrix(rh)

            smpl_out = self.smplx(
                global_orient = grot_mat,
                body_pose = pose_mat,
                betas = betas,
                transl = trans,
                left_hand_pose = lh_mat,
                right_hand_pose = rh_mat,
            )
            verts3d = smpl_out.vertices
            lod6 = torch.matmul(smplx2lod, verts3d)
            loss = F.l1_loss(lod6, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        grot = axis_angle_to_matrix(grot)
        pose = axis_angle_to_matrix(pose)
        lh = axis_angle_to_matrix(lh)
        rh = axis_angle_to_matrix(rh)

        grot = grot.detach().cpu()
        pose = pose.detach().cpu()
        betas = betas.detach().cpu()
        trans = trans.detach().cpu()
        lh = lh.detach().cpu()
        rh = rh.detach().cpu()

        return grot, pose, betas, trans, lh, rh


    def optimization_v0(self, target, grot, pose, betas, trans, lh, rh, iters=200):

        grot, pose, betas, trans = self.optimize_body(target, grot, pose, betas, trans, iters=200)
        lh, rh = self.optimize_hands(target, grot, pose, betas, trans, lh, rh, iters=200)

        return grot, pose, betas, trans, lh, rh
    

    def optimize_hands(self, target, grot, pose, betas, trans, lh, rh, iters=200):
        target = target.clone().cuda()
        grot = grot.clone().cuda()
        pose = pose.clone().cuda()
        betas = betas.clone().cuda()
        trans = trans.clone().cuda()
        lh = lh.clone().cuda()
        rh = rh.clone().cuda()

        lh = matrix_to_axis_angle(lh)
        rh = matrix_to_axis_angle(rh)
        lh.requires_grad = True
        rh.requires_grad = True

        smplx2lod = self.smplx2lod6
        optimizer = torch.optim.AdamW(params=[lh, rh], lr=1e-2)

        # Create the scheduler
        def lr_lambda(step):
            duration = 20
            if step < duration:
                return step / duration  
            return 1.0
        scheduler = LambdaLR(optimizer, lr_lambda)

        for i in range(iters):
            lh_mat = axis_angle_to_matrix(lh)
            rh_mat = axis_angle_to_matrix(rh)

            smpl_out = self.smplx(
                global_orient = grot,
                body_pose = pose,
                betas = betas,
                transl = trans,
                left_hand_pose = lh_mat,
                right_hand_pose = rh_mat
            )
            verts3d = smpl_out.vertices
            lod6 = torch.matmul(smplx2lod, verts3d)
            loss = F.l1_loss(lod6, target)
    
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        lh = axis_angle_to_matrix(lh).detach().cpu()
        rh = axis_angle_to_matrix(rh).detach().cpu()

        return lh, rh


    def optimize_body(self, target, grot, pose, betas, trans, iters=200):
        target = target.clone().cuda()
        grot = grot.clone().cuda()
        pose = pose.clone().cuda()
        betas = betas.clone().cuda()
        trans = trans.clone().cuda()

        grot = matrix_to_axis_angle(grot)
        pose = matrix_to_axis_angle(pose)

        grot.requires_grad = True
        pose.requires_grad = True
        betas.requires_grad = True
        trans.requires_grad = True

        smplx2lod = self.smplx2lod6
        optimizer = torch.optim.AdamW(params=[grot, pose, betas, trans], lr=2e-2)

        # Create the scheduler
        def lr_lambda(step):
            duration = 20
            if step < duration:
                return step / duration  
            return 1.0
        scheduler = LambdaLR(optimizer, lr_lambda)

        for i in range(iters):
            grot_mat = axis_angle_to_matrix(grot)
            pose_mat = axis_angle_to_matrix(pose)

            smpl_out = self.smplx(
                global_orient = grot_mat,
                body_pose = pose_mat,
                betas = betas,
                transl = trans,
            )
            verts3d = smpl_out.vertices
            lod6 = torch.matmul(smplx2lod, verts3d)
            loss = F.l1_loss(lod6, target)
    
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        grot = axis_angle_to_matrix(grot)
        pose = axis_angle_to_matrix(pose)

        grot = grot.detach().cpu()
        pose = pose.detach().cpu()
        betas = betas.detach().cpu()
        trans = trans.detach().cpu()

        return grot, pose, betas, trans