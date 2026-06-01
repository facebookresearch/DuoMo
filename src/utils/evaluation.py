# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from collections import defaultdict
from .eval_utils import *


def evalutate_world_accuracy(gt_j3d, gt_v3d, pred_j3d, pred_v3d, 
                             valid=None, accumulator=None, summary=False):
    if valid is None:
        valid = torch.ones([len(gt_j3d)])
    
    if accumulator is None:
        accumulator = defaultdict(list)

    # -- Valid
    gt_j3d = gt_j3d[valid]
    pred_j3d = pred_j3d[valid] 

    # -- Error: world space
    m2mm = 1e3
    chunk_length = 100
    w_mpjpe, wa_mpjpe = [], []
    for start in range(0, valid.sum() - chunk_length, chunk_length):
        end = start + chunk_length
        if start + 2 * chunk_length > valid.sum(): end = valid.sum() - 1
        
        target_j3d = gt_j3d[start:end].clone().cpu()
        source_j3d = pred_j3d[start:end].clone().cpu()
        
        w_j3d = first_align_joints(target_j3d, source_j3d)
        wa_j3d = global_align_joints(target_j3d, source_j3d)
        
        w_jpe = compute_jpe(target_j3d, w_j3d)
        wa_jpe = compute_jpe(target_j3d, wa_j3d)
        w_mpjpe.append(w_jpe)
        wa_mpjpe.append(wa_jpe)

    w_mpjpe = np.concatenate(w_mpjpe) * m2mm
    wa_mpjpe = np.concatenate(wa_mpjpe) * m2mm  
    rte_align_all = compute_rte(gt_j3d[:,0].cpu(), pred_j3d[:,0].cpu()) * 1e2 
    foot_slide = compute_foot_sliding(gt_v3d, pred_v3d) * m2mm
    jitter = compute_jitter(pred_j3d)

    accumulator['wa_mpjpe'].append(wa_mpjpe)
    accumulator['w_mpjpe'].append(w_mpjpe)
    accumulator['rte'].append(rte_align_all)
    accumulator['jitter'].append(jitter)
    accumulator['foot_slide'].append(foot_slide)

    # -- Summary
    if summary:
        wa_mpjpe = np.concatenate(accumulator['wa_mpjpe']).mean()
        w_mpjpe = np.concatenate(accumulator['w_mpjpe']).mean()
        rte = np.concatenate(accumulator['rte']).mean()
        jitter = np.concatenate(accumulator['jitter']).mean()
        fs = np.concatenate(accumulator['foot_slide']).mean()
        
        print(f"WA-MPJPE: {wa_mpjpe:.1f} | W-MPJPE: {w_mpjpe:.1f} | RTE: {rte:.1f} | JITTER: {jitter:.1f} | FS: {fs:.1f}")
            
    return accumulator


def evalutate_world_accuracy_full(gt_j3d, gt_v3d, pred_j3d, pred_v3d, 
                                  valid=None, accumulator=None, summary=False):
    if valid is None:
        valid = torch.ones([len(gt_j3d)])
    
    if accumulator is None:
        accumulator = defaultdict(list)

    # -- Error: world space
    m2mm = 1e3
    chunk_length = 100
    w_mpjpe, wa_mpjpe = [], []
    for start in range(0, len(valid) - chunk_length, chunk_length):
        end = start + chunk_length
        if start + 2 * chunk_length > len(valid): end = len(valid)
        
        target_j3d = gt_j3d[start:end].clone().cpu()
        source_j3d = pred_j3d[start:end].clone().cpu()
        
        w_j3d = first_align_joints(target_j3d, source_j3d)
        wa_j3d = global_align_joints(target_j3d, source_j3d)
        
        w_jpe = compute_jpe(target_j3d, w_j3d)
        wa_jpe = compute_jpe(target_j3d, wa_j3d)
        w_mpjpe.append(w_jpe)
        wa_mpjpe.append(wa_jpe)

    w_mpjpe = np.concatenate(w_mpjpe) * m2mm
    wa_mpjpe = np.concatenate(wa_mpjpe) * m2mm  
    rte_align_all = compute_rte(gt_j3d[:,0].cpu(), pred_j3d[:,0].cpu()) * 1e2 
    foot_slide = compute_foot_sliding(gt_v3d, pred_v3d) * m2mm
    jitter = compute_jitter(pred_j3d)

    w_mpjpe_inv = w_mpjpe[~valid]
    wa_mpjpe_inv = wa_mpjpe[~valid]
    rte_inv = rte_align_all[~valid]

    accumulator['wa_mpjpe'].append(wa_mpjpe)
    accumulator['w_mpjpe'].append(w_mpjpe)
    accumulator['rte'].append(rte_align_all)
    accumulator['jitter'].append(jitter)
    accumulator['foot_slide'].append(foot_slide)

    accumulator['wa_mpjpe_inv'].append(wa_mpjpe_inv)
    accumulator['w_mpjpe_inv'].append(w_mpjpe_inv)
    accumulator['rte_inv'].append(rte_inv)

    # -- Summary
    if summary:
        wa_mpjpe = np.concatenate(accumulator['wa_mpjpe']).mean()
        w_mpjpe = np.concatenate(accumulator['w_mpjpe']).mean()
        rte = np.concatenate(accumulator['rte']).mean()
        jitter = np.concatenate(accumulator['jitter']).mean()
        fs = np.concatenate(accumulator['foot_slide']).mean()

        wa_mpjpe_inv = np.concatenate(accumulator['wa_mpjpe_inv']).mean()
        w_mpjpe_inv = np.concatenate(accumulator['w_mpjpe_inv']).mean()
        rte_inv = np.concatenate(accumulator['rte_inv']).mean()
        
        print(f"WA-MPJPE: {wa_mpjpe:.1f} | W-MPJPE: {w_mpjpe:.1f} | RTE: {rte:.1f} | JITTER: {jitter:.1f} | FS: {fs:.1f}")
        print(f"WA-MPJPE-Occ: {wa_mpjpe_inv:.1f} | W-MPJPE-Occ: {w_mpjpe_inv:.1f} | RTE-Occ: {rte_inv:.1f}")
            
    return accumulator


def evalutate_cam_accuracy(gt_j3d, gt_v3d, pred_j3d, pred_v3d, 
                        valid=None, accumulator=None, summary=False, 
                        pelvis_idxs=[1,2]):
    if valid is None:
        valid = torch.ones([len(gt_j3d)])
    
    if accumulator is None:
        accumulator = defaultdict(list)

    # -- Valid
    gt_j3d = gt_j3d[valid]
    gt_v3d = gt_v3d[valid]
    pred_j3d = pred_j3d[valid] 
    pred_v3d = pred_v3d[valid]

    # -- Error: camera space
    m2mm = 1e3
    pred_j3d, gt_j3d, pred_v3d, gt_v3d = batch_align_by_pelvis(
        [pred_j3d, gt_j3d, pred_v3d, gt_v3d], pelvis_idxs=pelvis_idxs
    )
    S1_hat = batch_compute_similarity_transform_torch(pred_j3d, gt_j3d)

    pa_mpjpe = torch.sqrt(((S1_hat - gt_j3d) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy() * m2mm
    mpjpe = torch.sqrt(((pred_j3d - gt_j3d) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy() * m2mm
    pve = torch.sqrt(((pred_v3d - gt_v3d) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy() * m2mm

    accumulator['pa_mpjpe'].append(pa_mpjpe)
    accumulator['mpjpe'].append(mpjpe)
    accumulator['pve'].append(pve)

    # -- Summary
    if summary:
        pa = np.concatenate(accumulator['pa_mpjpe']).mean()
        mpjpe = np.concatenate(accumulator['mpjpe']).mean()
        pve = np.concatenate(accumulator['pve']).mean()
        
        print(f"PA-MPJPE: {pa:.1f} | MPJPE: {mpjpe:.1f} | PVE: {pve:.1f}")
            
    return accumulator