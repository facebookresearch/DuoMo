import os
import sys
import cv2
import json
import numpy as np
import torch
from tqdm import tqdm
from typedio.auto import typed
from glob import glob

sys.path.append('.')
sys.path.append('src')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from src.utils.system_paths import DATA_BASE_PATH, LO6D_TOPOLOGY_PATH
from pipeline.vitpose import ViTPose
from pipeline.vitpose.imutils import boxes_2_cs, crop_pad_resize, keypoints_to_bbox
from torch.utils.data import Dataset, DataLoader

topology_dict = typed.load(LO6D_TOPOLOGY_PATH)

def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

def main():
    split = 1
    emdb_label = f'{DATA_BASE_PATH}/emdb/emdb{split}_lod_labels.npz'
    data_dir = f'{DATA_BASE_PATH}/emdb'
    ann = dict(np.load(emdb_label, allow_pickle=True))

    bboxes = ann['boxes']
    imgnames = ann['imgnames']
    imgfiles = [f'{data_dir}/{name}' for name in imgnames]
    
    # vitpose
    vitpose = ViTPose(size='huge', pretrain=True).cuda()
    dsvit = vitpose.get_inference_dataset(imgfiles, bboxes)
    dlvit = DataLoader(dsvit, batch_size=64, shuffle=False, num_workers=16)

    keypoints = []
    for batch in tqdm(dlvit):
        crops, centers, scales = batch
        _, _, pred = vitpose.forward(crops.cuda(), 
                            centers.cuda(), 
                            scales.cuda()
                            )
        keypoints.extend(pred)

    keypoints = torch.stack(keypoints, dim=0).numpy()

    # save
    savefile = f'{data_dir}/emdb{split}_vitpose.npy'
    np.save(savefile, keypoints)

    return


if __name__ == "__main__":
    main()