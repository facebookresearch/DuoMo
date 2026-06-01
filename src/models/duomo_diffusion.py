# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import cv2
import json
import torch
import joblib
import torch.nn.functional as F
from omegaconf import OmegaConf
from smplx import SMPLLayer as SMPL
from smplx import SMPLXLayer as SMPLX

from .model_factory import create_model
from . import preprocessors as preprocessors
from ..utils.eval_utils import mesh_fft
from ..utils.system_paths import LO6D_JOINT_PATH, SMPL_MODEL_DIR, SMPLX_MODEL_DIR, SMPLX2SMPL
from ..utils.rotation_conversions import rotation_about_x, rotation_about_y
from ..vis.traj import fit_floor_height
from .converter import get_lod2smplx


class Mesh_Motion_Diffusion():
    def __init__(self, cam_model_dir, world_model_dir, device='cuda'):
        super().__init__()

        self.cs_model = self.create_cam_model(cam_model_dir)
        self.ws_model = self.create_world_model(world_model_dir)
        self.create_utilities(device)
    
    def create_cam_model(self, model_dir, device='cuda'):
        cfg_path = f'{model_dir}/config.yaml'
        cfg = OmegaConf.load(cfg_path)

        model = create_model(cfg)
        ckptf = f'{model_dir}/checkpoint.pt'
        ckpt = torch.load(ckptf, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'], strict=False)

        prep = preprocessors.PreprocessorChain(
                preprocessors.CenterMeshes(),
                preprocessors.LOD6GlobalNormalizer(),
                preprocessors.FlattenMeshes(),
                )
        
        model.eval()
        model.prep = prep
        model.to(device)
        model.prep.to(device)
        return model

    def create_world_model(self, model_dir, device='cuda'):
        cfg_path = f'{model_dir}/config.yaml'
        cfg = OmegaConf.load(cfg_path)

        model = create_model(cfg)
        ckptf = f'{model_dir}/checkpoint.pt'
        ckpt = torch.load(ckptf, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'], strict=False)
      
        model = model.to(device)
        prep = preprocessors.PreprocessorChain(
            preprocessors.WorldCenterMeshes(),
            preprocessors.LOD6WorldNormalizer(),
            preprocessors.WorldFlattenMeshes(),
        )

        model.eval()
        model.prep = prep
        model.to(device)
        model.prep.to(device)
    
        return model

    def create_utilities(self, device):
        self.smpl = SMPL(SMPL_MODEL_DIR).to(device)
        self.smplx = SMPLX(SMPLX_MODEL_DIR).to(device)
        self.lod2smplx = get_lod2smplx(device=device)
        self.lod2joints = torch.load(LO6D_JOINT_PATH).to_dense().to(device)
        self.smplx2smpl = torch.tensor(joblib.load(SMPLX2SMPL)['matrix']).float().to(device)
        self.j_regressor = self.smpl.J_regressor

    def recon_cs_motion(self, batch, steps, guide_scale):
        prep = self.cs_model.prep
        model = self.cs_model

        # Preprocess inputs
        batch = prep(batch)
        n_batch, T = batch['lo6d_mesh2d'].shape[:2]

        # Guidance function
        guidance = self.cs_guidance(batch, scale=guide_scale)
        
        # Cam-space DDIM
        model_inputs = model.model.prepare_cond(batch, T)
        sample = model.ddim(
                    shape=(n_batch,T,595*3+3), 
                    steps=steps, cfg_weight=0,
                    zero_noise=True,
                    guidance_fn=guidance,
                    guidance_type='x0',
                    **model_inputs,   
                )

        # Process outputs
        sample = {'lo6d_mesh': sample[..., :-3],
                 'lo6d_transl': sample[..., -3:]}
        sample = prep(sample, inverse=True)
        pred = sample['lo6d_mesh']

        # World-space lifting
        cam_motion = batch['cam_motion']
        R_1c = cam_motion[...,:3,:3]
        t_1c = cam_motion[...,:3,-1:]
        vw = pred @ R_1c.mT + t_1c.mT
        
        batch['lo6d_mesh_cam'] = pred
        batch['lo6d_mesh_lift']  = vw

        return batch
    
    def recon_ws_motion(self, batch, steps, guide_scale, cutoff_freq):
        prep = self.ws_model.prep
        model = self.ws_model

        # Preprocess inputs
        batch = prep(batch)
        n_batch, T = batch['lo6d_mesh_lift'].shape[:2]

        # Guidance function
        guidance = self.ws_guidance(batch, scale=guide_scale)
        
        # World-space DDIM
        model_inputs = model.model.prepare_cond(batch, T)
        sample = model.ddim(
                    shape=(n_batch,T, 595*3+3), 
                    steps=steps, cfg_weight=0,
                    zero_noise=True,
                    guidance_fn=guidance,
                    guidance_type='x0',
                    **model_inputs,   
                )
        
        # postprocess (e.g. de-normalization)
        sample = {'lo6d_mesh_1': sample[..., :-3],
                'lo6d_vel_1': sample[..., -3:],
                'lo6d_root_1': batch['lo6d_root_lift'],
                'lo6d_mesh_lift': batch['lo6d_mesh_lift'],
                'lo6d_vel_lift': batch['lo6d_vel_lift'],
                'lo6d_root_lift': batch['lo6d_root_lift'],
                'valid_frame': batch['valid_frame']}
        sample = prep(sample, inverse=True)

        # world lifting results 
        pred_lod6_cam = batch['lo6d_mesh_cam'].view(-1, 595, 3)
        pred_lod6_lift = sample['lo6d_mesh_lift'].view(-1, 595, 3)
        pred_lod6_world = sample['lo6d_mesh_1']       
        pred_lod6_world = mesh_fft(pred_lod6_world, cutoff_freq).view(-1, 595, 3)

        cam_motion = batch['cam_motion'].view(-1, 3, 4)
        valid_frame = batch['valid_frame'].view(-1)

        results = {'pred_lod6_world': pred_lod6_world,
                   'pred_lod6_lift': pred_lod6_lift,
                   'pred_lod6_cam': pred_lod6_cam,
                   'cam_motion': cam_motion,
                   'valid_frame': valid_frame,}
        
        return results

    @torch.no_grad()
    def reconstruct_motion(self, batch, steps=50, cs_guide_scale=0, ws_guide_scale=[0,0], include_smpl=True,
                           cutoff_freq=0.2):
        # DuoMo
        batch = self.recon_cs_motion(batch, steps, cs_guide_scale)
        results = self.recon_ws_motion(batch, steps, ws_guide_scale, cutoff_freq)

        # Post conversion
        valid_frame = results['valid_frame']
        pred_lod6_cam = results['pred_lod6_cam']
        pred_lod6_lift = results['pred_lod6_lift']
        pred_lod6_world = results['pred_lod6_world']
        
        if include_smpl:
            pred_v3d, pred_j3d = self.convert_smpl(pred_lod6_world, valid_frame)
            results['pred_v3d_world'] = pred_v3d
            results['pred_j3d_world'] = pred_j3d

            pred_v3d, pred_j3d = self.convert_smpl(pred_lod6_lift, valid_frame)
            results['pred_v3d_lift'] = pred_v3d
            results['pred_j3d_lift'] = pred_j3d

            pred_v3d, pred_j3d = self.convert_smpl(pred_lod6_cam, valid_frame)
            results['pred_v3d_cam'] = pred_v3d
            results['pred_j3d_cam'] = pred_j3d
        
        for k, v in results.items():
            results[k] = v.cpu()
        
        return results
    
    @torch.no_grad()
    def convert_smpl(self, pred_lod, valid=None): 
        # move lod to origin for better conversion
        rw = self.lod2joints @ pred_lod
        rw = rw[:,[12]]
        pred_lod = pred_lod - rw

        # trained converter
        pred_smplx = self.lod2smplx(pred_lod, inference=True)
        grot, pose, betas, trans, lh, rh = pred_smplx

        if valid is None:
            betas = betas.mean(dim=0, keepdim=True).repeat(len(grot), 1)
        else:
            valid = valid.bool()
            betas = betas[valid].mean(dim=0, keepdim=True).repeat(len(grot), 1)

        # return vertices and joints
        smplx_verts = self.smplx(global_orient = grot.cuda(),
                                body_pose = pose.cuda(),
                                betas = betas.cuda(),
                                transl = trans.cuda()).vertices
        
        pred_v3d = self.smplx2smpl @ smplx_verts
        pred_j3d = self.j_regressor @ pred_v3d

        pred_v3d += rw
        pred_j3d += rw

        return pred_v3d, pred_j3d
    
    def gravity_align(self, results, pitch, roll, method='ransac'):
        # pitch/roll from SPEC
        # Results to align with gravity
        cam_motion = results['cam_motion']
        pred_lod6_lift = results['pred_lod6_lift']
        pred_lod6_w = results['pred_lod6_world']

        # Convert to Gravity-aligned World Coordinate
        Rpitch = rotation_about_x(-pitch)[None, :3, :3]
        Rroll = rotation_about_y(roll)[None, :3, :3]
        T_w2g = Rpitch @ Rroll

        cam_motion = T_w2g @ cam_motion
        pred_lod6_lift = pred_lod6_lift @ T_w2g.mT
        pred_lod6_w = pred_lod6_w @ T_w2g.mT

        # Transform: flip y-z 
        R = torch.tensor([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]).float() @ torch.tensor([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]).float()
 
        pred_lod6_lift = pred_lod6_lift @ R.mT
        pred_lod6_w = pred_lod6_w @ R.mT

        offset = fit_floor_height(pred_lod6_w, method, 'y')
        pred_lod6_lift = pred_lod6_lift - offset
        pred_lod6_w = pred_lod6_w - offset

        cam_motion = R @ cam_motion
        cam_motion[:,:,-1] -= offset

        # Gravity-aligned results
        results['cam_motion'] = cam_motion
        results['pred_lod6_lift'] = pred_lod6_lift
        results['pred_lod6_world'] = pred_lod6_w

        # If SMPL is available, align it too
        if results.get('pred_v3d_world') is not None:
            pred_v3d_w = results['pred_v3d_world']
            pred_v3d_w = pred_v3d_w @ T_w2g.mT
            pred_v3d_w = pred_v3d_w @ R.mT
            pred_v3d_w = pred_v3d_w - offset
            results['pred_v3d_world'] = pred_v3d_w

        return results


    def cs_guidance(self, batch, scale=100):
        # Cam-space guidance functional
        if scale <= 0:
            return None
        
        preps = self.cs_model.prep.preprocessors
        cam_k = batch['cam_k']
        dkp = batch['lo6d_mesh2d'].unflatten(-1, (-1,3))
        conf = dkp[..., [-1]] > 1e-6
        
        def compute_xyxy_bbox_torch(points: torch.Tensor, conf) -> torch.Tensor:
            """
            Computes a bounding box from a set of 2D points, considering only visible points.

            Args:
                points (torch.Tensor): A tensor of shape (..., num_points, 3) where the last
                                    dimension is (x, y, confidence). A confidence score of 0
                                    indicates an invisible point.
                scale (float): A scaling factor to apply to the bounding box size.

            Returns:
                torch.Tensor: The computed bounding box in [x_min, y_min, x_max, y_max] format.
                            If no points are visible, returns a zero-area bbox [0, 0, 0, 0].
            """

            # Create a boolean mask for visible points (confidence > 0)
            visible_mask = conf[..., -1]
            
            # Handle the edge case where no points are visible for an item in the batch.
            # This prevents errors from min/max on an empty set of valid points.
            has_visible_points = torch.any(visible_mask, dim=-1, keepdim=True)

            # Separate x and y coordinates
            x_coords = points[..., 0]
            y_coords = points[..., 1]

            # Replace coordinates of invisible points with values that won't affect min/max
            # - For min(), replace with positive infinity.
            # - For max(), replace with negative infinity.
            x_for_min = torch.where(visible_mask, x_coords, torch.tensor(float('inf'), device=points.device))
            y_for_min = torch.where(visible_mask, y_coords, torch.tensor(float('inf'), device=points.device))
            
            x_for_max = torch.where(visible_mask, x_coords, torch.tensor(float('-inf'), device=points.device))
            y_for_max = torch.where(visible_mask, y_coords, torch.tensor(float('-inf'), device=points.device))

            # Find the min/max coordinates from the masked values
            x_min = torch.min(x_for_min, dim=-1)[0]
            y_min = torch.min(y_for_min, dim=-1)[0]
            x_max = torch.max(x_for_max, dim=-1)[0]
            y_max = torch.max(y_for_max, dim=-1)[0]

            # Replace inf/-inf with 0 for cases with no visible points
            x_min = torch.where(has_visible_points.squeeze(-1), x_min, 0)
            y_min = torch.where(has_visible_points.squeeze(-1), y_min, 0)
            x_max = torch.where(has_visible_points.squeeze(-1), x_max, 0)
            y_max = torch.where(has_visible_points.squeeze(-1), y_max, 0)

            # Compute center and size
            cx = (x_min + x_max) / 2
            cy = (y_min + y_max) / 2
            bw = (x_max - x_min)
            bh = (y_max - y_min)

            # Recalculate corners from the scaled center and size
            x_min_scaled = cx - bw / 2
            y_min_scaled = cy - bh / 2
            x_max_scaled = cx + bw / 2
            y_max_scaled = cy + bh / 2
            
            return torch.stack([x_min_scaled, y_min_scaled, x_max_scaled, y_max_scaled], dim=-1)

        def normalize_points_to_bbox(points: torch.Tensor, bboxes: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
            """
            Normalizes 2D keypoints to the range [-1, 1] relative to their bounding boxes.

            Args:
                points (torch.Tensor): The keypoints to normalize, with shape (..., num_points, 3)
                                    where the last dimension is (x, y, confidence).
                bboxes (torch.Tensor): The corresponding bounding boxes in [x_min, y_min, x_max, y_max]
                                    format, with shape (..., 4).
                epsilon (float): A small value to add to the denominator to prevent division by zero.

            Returns:
                torch.Tensor: The normalized keypoints with the same shape as the input `points`.
                            The confidence score is preserved.
            """
            # Extract bounding box components
            # Add a dimension for broadcasting across the points
            x_min = bboxes[..., None, 0:1]
            y_min = bboxes[..., None, 1:2]
            x_max = bboxes[..., None, 2:3]
            y_max = bboxes[..., None, 3:4]

            # Calculate bounding box width and height
            bbox_width = (x_max - x_min)
            bbox_height = (y_max - y_min)
            bbox_size = torch.cat([bbox_height, bbox_width], dim=-1).max(dim=-1, keepdim=True)[0]

            # Extract point coordinates and confidence
            points_x = points[..., 0:1]
            points_y = points[..., 1:2]
        
            # --- Normalization Logic ---
            # 1. Shift points so the bbox top-left is at the origin (0,0)
            shifted_x = points_x - x_min
            shifted_y = points_y - y_min

            # 2. Scale points to the range [0, 1] by dividing by bbox size
            # 3. Scale and shift to the final range [-1, 1]
            # The formula is: new_val = 2 * (val / size) - 1
            normalized_x = 2 * (shifted_x / (bbox_size + epsilon)) - 1
            normalized_y = 2 * (shifted_y / (bbox_size + epsilon)) - 1

            # Recombine the normalized coordinates with the original confidence scores
            return torch.cat([normalized_x, normalized_y], dim=-1)

        def reprojection_loss(sample):
            pred_lod = sample['lo6d_mesh']
        
            pv2d = pred_lod @ cam_k.mT
            pv2d = (pv2d/(pv2d[...,[-1]]+1e-6))[...,:2]

            bboxes = compute_xyxy_bbox_torch(dkp, conf)
            kpts = normalize_points_to_bbox(dkp, bboxes) * conf
            pred_kpts = normalize_points_to_bbox(pv2d, bboxes)

            loss = F.mse_loss(pred_kpts, kpts, reduction="none") * conf
            loss = loss.sum() / conf.sum()
            return loss

        def total_guidance(x0, t_curr, scale=scale):
            guidance_stop = 50
            if t_curr < guidance_stop:
                scale = 0
            
            mesh = x0[..., :-3]#.detach().requires_grad_(False)
            transl = x0[...,  -3:]#.detach().requires_grad_(False)
            sample = {'lo6d_mesh': mesh,
                    'lo6d_transl': transl}

            for prep in reversed(preps):
                sample = prep._unapply_preprocessor(sample)
            
            loss = reprojection_loss(sample) 
            loss = loss * scale
            return loss

        return total_guidance

    def ws_guidance(self, batch, scale=[1.0, 500, 500], stop=50):
        # World-space guidance functional
        if sum(scale) <= 0:
            return None
        
        preps = self.ws_model.prep.preprocessors
        valid_frame = batch['valid_frame']
        cam_motion = batch['cam_motion']
        cam_k = batch['cam_k']
        dkp = batch['lo6d_mesh2d'].unflatten(-1, (-1,3))
        conf = dkp[..., [-1]] > 0

        R_1c = cam_motion[..., :3, :3]
        T_1c = cam_motion[..., :3, -1:]
        R_c1 = R_1c.mT
        T_c1 = - R_1c.mT @ T_1c 

        def compute_acceleration(joints, fps=30):
            """Computes the magnitude of acceleration for each frame."""
            # Acceleration is the second derivative of position
            # Uses finite difference: (p_t - 2*p_{t-1} + p_{t-2}) / (Δt)^2
            accel = torch.norm(
                (joints[2:] - 2 * joints[1:-1] + joints[:-2]) * (fps**2),
                dim=2,
            ).mean(dim=-1)
            return accel
        
        def jitter_loss(sample):
            pred_lod = sample['lo6d_mesh_1']
            pred_lod = mesh_fft(pred_lod).view(-1,595,3)

            jitter = compute_acceleration(pred_lod) 
            loss = F.mse_loss(jitter, torch.zeros_like(jitter))
            return loss
        
        def reprojection_loss(sample):

            # Intergrate velocity and cut gradient
            vel = sample['lo6d_vel_1']
            meshes = sample['lo6d_mesh_1'].detach()
            root = sample['lo6d_root_1'].detach()

            ### Initial pos
            init_pos = []
            displacements = torch.cumsum(vel, dim=1)
            for v, r, d in zip(valid_frame, root, displacements):
                first = v.argmax().item()  # first nonzero
                first_root = r[[first]] - d[[first]]
                init_pos.append(first_root)
            init_pos = torch.stack(init_pos)
            init_pos = init_pos.detach()
            
            ### Integrate velocity
            # displacements = torch.cumsum(vel, dim=1)
            # root = init_pos + displacements
            # root = get_chunked_positions(vel, 120, init_pos)
            root = get_sliding_window_positions(vel, 120, init_pos)
            pred_lod = meshes + root

            # Computer reprojection 
            pred_lod = pred_lod @ R_c1.mT + T_c1.mT
           
            pv2d = pred_lod @ cam_k.mT
            pv2d = (pv2d/(pv2d[...,[-1]]+1e-6))[...,:2]

            bboxes = compute_xyxy_bbox_torch(dkp, conf)
            kpts = normalize_points_to_bbox(dkp, bboxes) * conf
            pred_kpts = normalize_points_to_bbox(pv2d, bboxes)

            # loss = F.mse_loss(pred_kpts[:,500], kpts[:,500], reduction="none") * conf[:,500]
            # loss = F.l1_loss(pred_kpts[:,::120], kpts[:,::120], reduction="none") * conf[:,::120]
            loss = F.l1_loss(pred_kpts, kpts, reduction="none") * conf
            loss = loss.clamp(0.0, 10.0)
            loss = loss.sum() / conf.sum()
            return loss

        def position_loss(sample):
            valid = batch['valid_frame'].detach()
            traj = batch['lo6d_root_lift'].detach()
            vel = sample['lo6d_vel_1']

            loss = 0
            for v, t, vl in zip(valid, traj, vel): # batch dim
                segments = find_false_segments(v.bool())
                for (s, length) in segments:
                    if s<=0 or length <= 60 or s+length >= len(t): # 60 for ego
                        continue
                    pred_disp = vl[s:s+length+1].sum(dim=0)
                    target_disp = t[s+length] - t[s-1]
                    loss += F.mse_loss(target_disp, pred_disp)

            return loss
        
        def total_guidance(x0, t_curr):
            sample = {'lo6d_mesh_1': x0[..., :-3],
                      'lo6d_vel_1': x0[..., -3:],
                      'lo6d_root_1': batch['lo6d_root_lift'].detach()}
            
            loss = 0
            sample = preps[2]._unapply_preprocessor(sample)
            sample = preps[1]._unapply_preprocessor(sample)
            
            if t_curr > stop and scale[1] > 0:
            # if scale[1] > 0:
                loss += reprojection_loss(sample) * scale[1]
            
            sample = preps[0]._unapply_preprocessor(sample)
            loss += jitter_loss(sample) * scale[0]

            if t_curr > 100 and scale[2] > 0:
                loss += position_loss(sample) * scale[2]

            return loss
        
        return total_guidance
    

def get_sliding_window_positions(vel, window_size=120, initial_position=None):
    """
    Computes global positions with a sliding gradient window using
    an EFFICIENT VECTORIZED implementation.

    The gradient for the position at any frame 'f' will only flow
    back to the velocities in the window [f - window_size + 1, f].

    pos[f] = sum(vel[0:start]).detach() + sum(vel[start:f+1]) + init_pos
    
    Args:
        vel (torch.Tensor): The velocity tensor. Shape [B, Total_Frames, 3]
        window_size (int): The number of frames for the gradient window.
        initial_position (torch.Tensor, optional): The starting position.
            Shape [B, 3]. Defaults to zeros.

    Returns:
        torch.Tensor: The global positions. Shape [B, Total_Frames, 3]
    """
    
    B, Total_Frames = vel.shape[:2]
    device = vel.device

    # 1. Calculate the prefix sum (cumsum) of all velocities ONCE.
    full_displacements = torch.cumsum(vel, dim=1)

    # 2. Prepend a zero tensor to represent displacement at "frame -1"
    # Shape: [B, Total_Frames + 1, D]
    padded_displacements = torch.cat(
        [torch.zeros_like(vel[:, 0:1, :]), full_displacements],
        dim=1
    )
    
    # 3. 💡 Create the indices for all frames AT ONCE
    
    # [0, 1, 2, ..., Total_Frames - 1]
    f_indices = torch.arange(Total_Frames, device=device) 
    
    # Indices for the *current* frame's displacement: [1, 2, ..., Total_Frames]
    current_f_indices = f_indices + 1
    
    # Indices for the *start* of the gradient window: [0, 0, ..., 1, 2, ...]
    start_f_indices = torch.clamp(f_indices - window_size + 1, min=0)

    # 4. 💡 GATHER all displacements in a single, vectorized operation
    
    # --- Chunk 1: sum(vel[0 : start_f_idx]). Detach it. ---
    # Shape: [B, Total_Frames, D]
    base_displacements = padded_displacements[:, start_f_indices, :].detach()

    # --- Chunk 2: sum(vel[start_f_idx : f+1]) ---
    # This is: sum(vel[0:f+1]) - sum(vel[0:start_f_idx])
    
    # Get sum(vel[0:f+1]) for all f. Shape: [B, Total_Frames, D]
    current_displacements = padded_displacements[:, current_f_indices, :]
    
    # Get sum(vel[0:start_f_idx]) for all f. Shape: [B, Total_Frames, D]
    # THIS tensor still has the gradient connection!
    start_displacements_attached = padded_displacements[:, start_f_indices, :]

    # window_displacement = current_displacements - start_displacements_attached
    window_displacements = (current_displacements - start_displacements_attached)

    # 5. Add the two chunks together
    # Gradient flows from window_displacements, but stops at base_displacements
    global_displacements = base_displacements + window_displacements

    # 6. Add the initial position at the end
    if initial_position is None:
        initial_position = torch.zeros_like(vel) # Shape [B, 3]
        
    global_positions = global_displacements + initial_position
    
    return global_positions


def get_chunked_positions(vel, chunk_size=120, initial_position=None):
    """
    Computes global positions from velocities with chunked gradient history.

    The gradient from a position in a chunk will only flow back to the
    velocities *within* that chunk, not to any previous chunks.
    
    Args:
        vel (torch.Tensor): The velocity tensor. Shape [B, Total_Frames, 3]
        chunk_size (int): The number of frames per gradient chunk.
        initial_position (torch.Tensor, optional): The starting position. 
            Shape [B, 3]. Defaults to zeros.

    Returns:
        torch.Tensor: The global positions. Shape [B, Total_Frames, 3]
    """
    if initial_position is None:
        initial_position = torch.zeros_like(vel[:, 0, :, :]) # Shape [B, 3]

    B, Total_Frames = vel.shape[:2]
    num_chunks = (Total_Frames + chunk_size - 1) // chunk_size # Handle partial chunks
    
    all_positions = []
    current_position = initial_position

    for k in range(num_chunks):
        # 1. Get the velocities for the current chunk
        start_idx = k * chunk_size
        end_idx = min((k + 1) * chunk_size, Total_Frames)
        chunk_velocities = vel[:, start_idx:end_idx, :]
        
        # 2. Calculate displacements *within* this chunk
        chunk_displacements = torch.cumsum(chunk_velocities, dim=1)
        
        # 3. CRITICAL STEP: Add to the *detached* base position
        # This stops the gradient from Loss[240] flowing back to vel[0:119]
        base_position = current_position.detach() # [B, 1, 3]
        chunk_positions = base_position + chunk_displacements  # [B, chunk_size, 3]
        all_positions.append(chunk_positions)
        
        # 4. Update the current_position for the *next* loop's calculation
        # This tensor still has its gradient history (which is fine),
        # but it will be detached in the next iteration.
        current_position = chunk_positions[:, -1, :]

    # Concatenate all chunk positions back into a single tensor
    global_positions = torch.cat(all_positions, dim=1)
    
    return global_positions


def compute_xyxy_bbox_torch(points: torch.Tensor, conf) -> torch.Tensor:
    """
    Computes a bounding box from a set of 2D points, considering only visible points.

    Args:
        points (torch.Tensor): A tensor of shape (..., num_points, 3) where the last
                            dimension is (x, y, confidence). A confidence score of 0
                            indicates an invisible point.
        scale (float): A scaling factor to apply to the bounding box size.

    Returns:
        torch.Tensor: The computed bounding box in [x_min, y_min, x_max, y_max] format.
                    If no points are visible, returns a zero-area bbox [0, 0, 0, 0].
    """

    # Create a boolean mask for visible points (confidence > 0)
    visible_mask = conf[..., -1]
    
    # Handle the edge case where no points are visible for an item in the batch.
    # This prevents errors from min/max on an empty set of valid points.
    has_visible_points = torch.any(visible_mask, dim=-1, keepdim=True)

    # Separate x and y coordinates
    x_coords = points[..., 0]
    y_coords = points[..., 1]

    # Replace coordinates of invisible points with values that won't affect min/max
    # - For min(), replace with positive infinity.
    # - For max(), replace with negative infinity.
    x_for_min = torch.where(visible_mask, x_coords, torch.tensor(float('inf'), device=points.device))
    y_for_min = torch.where(visible_mask, y_coords, torch.tensor(float('inf'), device=points.device))
    
    x_for_max = torch.where(visible_mask, x_coords, torch.tensor(float('-inf'), device=points.device))
    y_for_max = torch.where(visible_mask, y_coords, torch.tensor(float('-inf'), device=points.device))

    # Find the min/max coordinates from the masked values
    x_min = torch.min(x_for_min, dim=-1)[0]
    y_min = torch.min(y_for_min, dim=-1)[0]
    x_max = torch.max(x_for_max, dim=-1)[0]
    y_max = torch.max(y_for_max, dim=-1)[0]

    # Replace inf/-inf with 0 for cases with no visible points
    x_min = torch.where(has_visible_points.squeeze(-1), x_min, 0)
    y_min = torch.where(has_visible_points.squeeze(-1), y_min, 0)
    x_max = torch.where(has_visible_points.squeeze(-1), x_max, 0)
    y_max = torch.where(has_visible_points.squeeze(-1), y_max, 0)

    # Compute center and size
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    bw = (x_max - x_min)
    bh = (y_max - y_min)

    # Recalculate corners from the scaled center and size
    x_min_scaled = cx - bw / 2
    y_min_scaled = cy - bh / 2
    x_max_scaled = cx + bw / 2
    y_max_scaled = cy + bh / 2
    
    return torch.stack([x_min_scaled, y_min_scaled, x_max_scaled, y_max_scaled], dim=-1)


def normalize_points_to_bbox(points: torch.Tensor, bboxes: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """
    Normalizes 2D keypoints to the range [-1, 1] relative to their bounding boxes.

    Args:
        points (torch.Tensor): The keypoints to normalize, with shape (..., num_points, 3)
                            where the last dimension is (x, y, confidence).
        bboxes (torch.Tensor): The corresponding bounding boxes in [x_min, y_min, x_max, y_max]
                            format, with shape (..., 4).
        epsilon (float): A small value to add to the denominator to prevent division by zero.

    Returns:
        torch.Tensor: The normalized keypoints with the same shape as the input `points`.
                    The confidence score is preserved.
    """
    # Extract bounding box components
    # Add a dimension for broadcasting across the points
    x_min = bboxes[..., None, 0:1]
    y_min = bboxes[..., None, 1:2]
    x_max = bboxes[..., None, 2:3]
    y_max = bboxes[..., None, 3:4]

    # Calculate bounding box width and height
    bbox_width = (x_max - x_min)
    bbox_height = (y_max - y_min)
    bbox_size = torch.cat([bbox_height, bbox_width], dim=-1).max(dim=-1, keepdim=True)[0]

    # Extract point coordinates and confidence
    points_x = points[..., 0:1]
    points_y = points[..., 1:2]

    # --- Normalization Logic ---
    # 1. Shift points so the bbox top-left is at the origin (0,0)
    shifted_x = points_x - x_min
    shifted_y = points_y - y_min

    # 2. Scale points to the range [0, 1] by dividing by bbox size
    # 3. Scale and shift to the final range [-1, 1]
    # The formula is: new_val = 2 * (val / size) - 1
    normalized_x = 2 * (shifted_x / (bbox_size + epsilon)) - 1
    normalized_y = 2 * (shifted_y / (bbox_size + epsilon)) - 1

    # Recombine the normalized coordinates with the original confidence scores
    return torch.cat([normalized_x, normalized_y], dim=-1)


def find_false_segments(boolean_list):
    segments = []
    start = None
    for i, val in enumerate(boolean_list):
        if not val:
            if start is None:
                start = i  # Start of a new False segment
        else:
            if start is not None:
                segments.append((start, i - start))  # (start_index, length)
                start = None
    # Handle case where list ends with a False segment
    if start is not None:
        segments.append((start, len(boolean_list) - start))
    return segments