# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
import torch
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp


class Camera_Motion_Generator():
    """
    Generates camera motion from a sequence of target camera poses.

    This class takes a list of distinct camera positions and orientations (keyframes) 
    and computes the intermediate motion required to transition sequentially from 
    the first to the last camera.

    We use this class to generate camera motion from a multiview setup (e.g. the Goliath dataset)
    """
    def __init__(self,):
        return

    def interp_cameras(self, Rt_list, K_list, num_steps=200, center=None):
        num_seg = len(Rt_list) - 1
        steps_per = [math.floor(num_steps / num_seg)] * num_seg
        steps_per[-1] += num_steps - sum(steps_per)

        K_interp = []
        Rt_interp = []
        for i in range(num_seg):
            Rt1, Rt2 = Rt_list[i:i+2]
            K1, K2 = K_list[i:i+2]
            steps = steps_per[i]
            K_interp.append(self.interp_intrinsics(K1, K2, num_steps=steps))
            Rt_interp.append(self.interp_extrinsics(Rt1, Rt2, num_steps=steps, center=center))

        K_interp = torch.cat(K_interp)
        Rt_interp = torch.cat(Rt_interp)

        return Rt_interp, K_interp

    def interp_intrinsics(self, K1, K2, num_steps=200):
        """
        Linearly interpolate intrinsics from K1 to K2 over T steps.
        Supports shape [3, 3] or [B, 3, 3].
        """
        if K1.dim() == 2:
            T = num_steps
            K1, K2 = K1[None], K2[None]
        elif K1.dim() == 3:
            T = K1.shape[-3]
        
        alpha = torch.linspace(0, 1, T, device=K1.device).view(T, 1, 1)
        K_interp = K1 * (1-alpha) + K2 * alpha

        return K_interp  
    
    def interp_extrinsics(self, Rt1, Rt2, num_steps=200, center=None):
        # extrinsics --> pose
        pose1 = self.extrinsics_to_pose(Rt1)
        pose2 = self.extrinsics_to_pose(Rt2)
        R1 = pose1[...,:3,:3]
        R2 = pose2[...,:3,:3]
        P1 = pose1[:3, 3]
        P2 = pose2[:3, 3]

        # interpolation: Rotation
        rots = Rot.from_matrix([R1, R2])
        slerp = Slerp([0, 1], rots)

        times = torch.linspace(0, 1, num_steps) 
        R_ts = slerp(times).as_matrix()
        R_ts = torch.tensor(R_ts).float()

        # interpolation: Translation
        if center is None:
            D1 = pose1[:3, :3] @ torch.tensor([0,0,1]).to(pose1)
            D2 = pose2[:3, :3] @ torch.tensor([0,0,1]).to(pose1)
            center = self.compute_intersection_center(P1, D1, P2, D2)

        D1 = pose1[:3, :3] @ torch.tensor([0,0,1]).to(pose1)
        D2 = pose2[:3, :3] @ torch.tensor([0,0,1]).to(pose1)

        q1, q2 = find_closest_segment_to_point(P1, D1, P2, D2, center)
        centers = (1-times[:,None])*q1 + times[:,None]*q2

        r1 = torch.linalg.norm(P1 - centers[0], dim=-1)
        r2 = torch.linalg.norm(P2 - centers[-1], dim=-1)
        r_ts = (1-times)*r1 + times*r2
        f_ts = R_ts @ torch.tensor([0,0,1.]) 
        P_ts = centers - (r_ts[:,None] * f_ts)
        P_ts = P_ts[..., None]

        # pose --> extrinsics
        poses = torch.cat([R_ts, P_ts], dim=-1)
        cam_ext = self.pose_to_extrinsics(poses)
        return cam_ext.float()
    
    def extrinsics_to_motion(self, cam_ext):
        # camera motion
        R_cw = cam_ext[..., :3, :3]
        t_cw = cam_ext[..., :3, -1:]

        R_wc = R_cw.mT
        t_wc = - R_cw.mT @ t_cw

        R_wf = R_wc[0]
        t_wf = t_wc[0]
        R_fc = R_wf.mT @ R_wc
        t_fc = R_wf.mT @ (t_wc - t_wf)
        cam_motion = torch.cat([R_fc, t_fc], dim=-1)
       
        return cam_motion
    
    def extrinsics_to_pose(self, Rt):
        return self.invert_Rt(Rt)

    def pose_to_extrinsics(self, pose):
        return  self.invert_Rt(pose)
    
    def invert_Rt(self, Rt):
        R = Rt[..., :3, :3]
        t = Rt[..., :3, -1:]

        R_inv = R.mT
        t_inv = -R.mT @ t
        Rt_inv = torch.cat([R_inv, t_inv], dim=-1)
        return Rt_inv

    def compute_intersection_center(self, P1, D1, P2, D2):
        """
        Find midpoint of the shortest segment between lines
        L1: P1 + t D1,   L2: P2 + s D2
        as an approximate 'intersection'.
        """
        # normalize directions
        u1, u2 = D1/np.linalg.norm(D1), D2/np.linalg.norm(D2)
        v = P2 - P1
        a, b, c = u1.dot(u1), u1.dot(u2), u2.dot(u2)
        d, e = u1.dot(v),    u2.dot(v)
        denom = a*c - b*b
        if np.isclose(denom, 0):
            # nearly parallel: fallback to simple midpoint
            return 0.5*(P1 + P2)
        t = ( b*e - c*d ) / denom
        s = ( a*e - b*d ) / denom
        closest1 = P1 + t*u1
        closest2 = P2 + s*u2
        return 0.5*(closest1 + closest2)


def find_closest_segment_to_point(
    p1: torch.Tensor,
    v1: torch.Tensor,
    p2: torch.Tensor,
    v2: torch.Tensor,
    p0: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Finds the segment between two lines that is closest to a point p0.

    This is achieved by finding the points q1 and q2 on each line that are
    the orthogonal projections of p0 onto the lines. This method is very
    robust, especially for parallel or near-parallel lines.

    Args:
        p1, v1: Point and direction vector for Line 1.
        p2, v2: Point and direction vector for Line 2.
        p0: The 3D point to be close to.

    Returns:
        A tuple (q1, q2) representing the endpoints of the segment.
    """
    dtype = p1.dtype

    # Project p0 onto Line 1 to find q1
    u1 = p0 - p1
    # t1 = dot(u1, v1) / dot(v1, v1)
    t1 = torch.dot(u1, v1) / torch.dot(v1, v1)
    q1 = p1 + t1 * v1

    # Project p0 onto Line 2 to find q2
    u2 = p0 - p2
    # t2 = dot(u2, v2) / dot(v2, v2)
    t2 = torch.dot(u2, v2) / torch.dot(v2, v2)
    q2 = p2 + t2 * v2

    return q1, q2

def compute_camera_motion(cam_ext):
    """
    Compute camera motion from camera extrinsics
    """
    # camera motion
    R_cw = cam_ext[..., :3, :3]
    t_cw = cam_ext[..., :3, -1:]

    R_wc = R_cw.mT
    t_wc = - R_cw.mT @ t_cw

    R_wc0 = R_wc[0]
    t_wc0 = t_wc[0]
    R_0c = R_wc0.mT @ R_wc
    t_0c = R_wc0.mT @ (t_wc - t_wc0)
    cam_motion = torch.cat([R_0c, t_0c], dim=-1)
    
    return cam_motion

def get_camera_intrinsics(width=1000, height=1000, f_fullframe=43.3):
    """
    Creates a pinhole camera intrinsic matrix based on a 35mm full-frame equivalent focal length.
    
    Args:
        width (int): Image width in pixels.
        height (int): Image height in pixels.
        f_fullframe (float): Focal length in mm (35mm equivalent). 
                             43.3mm is roughly the diagonal of a 36x24mm sensor.
    
    Returns:
        width, height, K (3x3 torch.Tensor)
    """
    # 35mm full-frame sensor dimensions are 36mm x 24mm
    diag_fullframe = (24**2 + 36**2) ** 0.5  # ≈ 43.27mm
    diag_img = (width**2 + height**2) ** 0.5

    # Scale focal length from physical mm to pixels
    focal_length_px = (diag_img / diag_fullframe) * f_fullframe

    K = torch.eye(3)
    K[0, 0] = focal_length_px
    K[1, 1] = focal_length_px
    K[0, 2] = width / 2.0   # Principal point x (center)
    K[1, 2] = height / 2.0  # Principal point y (center)

    return width, height, K