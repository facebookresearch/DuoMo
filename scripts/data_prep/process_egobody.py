# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import ast
import tyro
import torch
import numpy as np
import json
import joblib
import pandas as pd
from glob import glob
from tqdm import tqdm
from collections import defaultdict


def process_egobody_data(release_data_root, recording_name):
    # Preprocess functioin: release_data_root, recording_name
    calib_trans_dir = os.path.join(release_data_root, 'calibrations', recording_name)  # extrinsics
    fpv_recording_dir = glob(os.path.join(release_data_root, 'egocentric_color', recording_name, '202*'))[0]

    ################################## read recording info
    df = pd.read_csv(os.path.join(release_data_root, 'data_info_release.csv'))
    recording_name_list = list(df['recording_name'])
    start_frame_list = list(df['start_frame'])
    end_frame_list = list(df['end_frame'])
    body_idx_fpv_list = list(df['body_idx_fpv'])

    body_idx_fpv_dict = dict(zip(recording_name_list, body_idx_fpv_list))
    start_frame_dict = dict(zip(recording_name_list, start_frame_list))
    end_frame_dict = dict(zip(recording_name_list, end_frame_list))
    # get body idx, gender for the interactee
    interactee_idx = int(body_idx_fpv_dict[recording_name].split(' ')[0])
    interactee_gender = body_idx_fpv_dict[recording_name].split(' ')[1]

    fitting_root_interactee = os.path.join(release_data_root, 'smplx_interactee_test', recording_name)

    start_frame = start_frame_dict[recording_name]
    end_frame = end_frame_dict[recording_name]

    ################################## read hololens world <-> kinect master RGB cam extrinsics
    holo2kinect_dir = os.path.join(calib_trans_dir, 'cal_trans', 'holo_to_kinect12.json')
    with open(holo2kinect_dir, 'r') as f:
        trans_holo2kinect = np.array(json.load(f)['trans'])
    trans_kinect2holo = np.linalg.inv(trans_holo2kinect)

    cam2world_dir = os.path.join(calib_trans_dir, 'cal_trans/kinect12_to_world')  # transformation from master kinect RGB camera to scene mesh
    cam2world_file = glob(f'{cam2world_dir}/*.json')[0]
    scene_name = os.path.basename(cam2world_file).split('.')[0]
    scene_dir = os.path.join(release_data_root, 'scene_mesh', scene_name)

    with open(cam2world_file, 'r') as f:
        trans_main_to_scene = np.array(json.load(f)['trans'])
        
    trans_scene_to_main = np.linalg.inv(trans_main_to_scene)
    T_m2w = torch.tensor(trans_main_to_scene).float()

    ################################## read hololens egocentric data
    ######## holo_frame_id_dict: key: frame_id, value: pv frame img path
    holo_pv_path_list = glob(os.path.join(fpv_recording_dir, 'PV', '*_frame_*.jpg'))
    holo_pv_path_list = sorted(holo_pv_path_list)
    holo_pv_path_list = [p.replace(release_data_root, '') for p in holo_pv_path_list]

    holo_frame_id_list = [os.path.basename(x).split('.')[0].split('_', 1)[1] for x in holo_pv_path_list]
    holo_frame_id_dict = dict(zip(holo_frame_id_list, holo_pv_path_list))
    # holo_timestamp_dict: key: timestamp, value: frame id
    holo_timestamp_list = [os.path.basename(x).split('_')[0] for x in holo_pv_path_list]
    holo_timestamp_dict = dict(zip(holo_timestamp_list, holo_frame_id_list))

    ######## read valid frame info and openpose 2d joints
    valid_frame_npz = os.path.join(fpv_recording_dir, 'valid_frame.npz')
    valid_frames = np.load(valid_frame_npz)
    assert len(valid_frames['valid']) == len(valid_frames['imgname'])
    holo_frame_id_all = [os.path.basename(x).split('.')[0].split('_', 1)[1] for x in valid_frames['imgname']]
    holo_valid_dict = dict(zip(holo_frame_id_all, valid_frames['valid']))  # 'frame_01888': True

    kp_npz = os.path.join(fpv_recording_dir, 'keypoints.npz')
    holo_2djoints_info = np.load(kp_npz)
    holo_frame_id_valid = [os.path.basename(x).split('.')[0].split('_', 1)[1] for x in holo_2djoints_info['imgname']]  # list of all valid frame names (e.x., 'frame_01888')
    holo_keypoint_dict = dict(zip(holo_frame_id_valid, holo_2djoints_info['keypoints']))


    ######## read hololens camera info
    # for each sequence: unique cx, cy, w, h
    # for each frame: different fx, fy, pv2world_transform
    pv_info_path = glob(os.path.join(fpv_recording_dir, '*_pv.txt'))[0]
    with open(pv_info_path) as f:
        lines = f.readlines()
    holo_cx, holo_cy, holo_w, holo_h = ast.literal_eval(lines[0])  # hololens pv camera infomation

    holo_fx_dict = {}
    holo_fy_dict = {}
    holo_pv2world_trans_dict = {}
    for i, frame in enumerate(lines[1:]):
        frame = frame.split((','))
        cur_timestamp = frame[0]  # string
        cur_fx = float(frame[1])
        cur_fy = float(frame[2])
        cur_pv2world_transform = np.array(frame[3:20]).astype(float).reshape((4, 4))

        if cur_timestamp in holo_timestamp_dict.keys():
            cur_frame_id = holo_timestamp_dict[cur_timestamp]
            holo_fx_dict[cur_frame_id] = cur_fx
            holo_fy_dict[cur_frame_id] = cur_fy
            holo_pv2world_trans_dict[cur_frame_id] = cur_pv2world_transform


    ######## get data for each holo frame
    proc_data = defaultdict(list)
    proc_data['gender'] = interactee_gender
    proc_data['scene_name'] = scene_name

    for i_frame in range(start_frame, end_frame+1):
        holo_frame_id = 'frame_{}'.format("%05d" % i_frame)

        if holo_frame_id not in holo_frame_id_dict.keys():  # the frame is dropped in hololens recording
            continue

        if not os.path.exists(os.path.join(fitting_root_interactee, 'body_idx_{}'.format(interactee_idx), 'results', holo_frame_id, '000.pkl')):
            print('interactee fitting {} do not exist!'.format(holo_frame_id))

        valid = holo_valid_dict[holo_frame_id]
        param = os.path.join(fitting_root_interactee, 'body_idx_{}'.format(interactee_idx), 'results', holo_frame_id, '000.pkl')
        param = joblib.load(param)

        orient = torch.tensor(param['global_orient'])
        pose = torch.tensor(param['body_pose'])
        betas = torch.tensor(param['betas'])
        transl = torch.tensor(param['transl'])
        lh = torch.tensor(param['left_hand_pose'])
        rh = torch.tensor(param['right_hand_pose'])

        fpv_img_path = os.path.join(fpv_recording_dir, 'PV', holo_frame_id_dict[holo_frame_id])
        cur_fx = holo_fx_dict[holo_frame_id]
        cur_fy = holo_fy_dict[holo_frame_id]
        cur_pv2world_transform = holo_pv2world_trans_dict[holo_frame_id]
        cur_world2pv_transform = np.linalg.inv(cur_pv2world_transform)

        T_m2h = trans_kinect2holo
        T_h2c = cur_world2pv_transform
        T_gl2cv = np.array([[1, 0, 0, 0],
                            [0, -1, 0, 0],
                            [0, 0, -1, 0],
                            [0, 0, 0, 1]])
        T_m2c = T_gl2cv @ T_h2c @ T_m2h
        T_m2c = torch.tensor(T_m2c).float()

        camera_center = np.array([holo_cx, holo_cy])
        cam_k = torch.tensor([[cur_fx, 0, holo_cx],
                            [0, cur_fy, holo_cy],
                            [0, 0, 1]])
        
        T_m2c = T_m2c.view(1, 4, 4)
        cam_k = cam_k.view(1, 3, 3)

        proc_data['valid'].append(valid)
        proc_data['imgnames'].append(fpv_img_path)
        proc_data['orient'].append(orient)
        proc_data['pose'].append(pose)
        proc_data['betas'].append(betas)
        proc_data['transl'].append(transl)
        proc_data['left_hand_pca'].append(lh)
        proc_data['right_hand_pca'].append(rh)
        proc_data['cam_int'].append(cam_k)
        proc_data['T_m2c'].append(T_m2c)

    for k, v in proc_data.items():
        if isinstance(v[0], torch.Tensor):
            proc_data[k] = torch.cat(v, dim=0)

    proc_data = dict(proc_data)
    proc_data['T_m2w'] = T_m2w
    proc_data['valid'] = torch.tensor(np.array(proc_data['valid']))

    return proc_data

def main(dataset_dir: str):
    release_data_root = dataset_dir
    data_split_info = pd.read_csv(os.path.join(release_data_root, 'data_splits.csv'))
    test_split_list = list(data_split_info['test'].dropna())
    proc_folder = 'data/processed/egobody_features/labels_lod6'

    for recording_name in tqdm(test_split_list):
        proc_data = process_egobody_data(release_data_root, recording_name)

        # Update the data
        feature_data = torch.load(f'{proc_folder}/{recording_name}.pt')
        for k, v in proc_data.items():
            feature_data[k] = v
        torch.save(feature_data, f'{proc_folder}/{recording_name}.pt')


if __name__ == "__main__":
    tyro.cli(main)