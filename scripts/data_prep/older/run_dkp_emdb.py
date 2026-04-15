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
from pipeline.dense2d import DKPModel
from torch.utils.data import Dataset, DataLoader

topology_dict = typed.load(LO6D_TOPOLOGY_PATH)

def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

def main():
    split = 2
    emdb_label = f'{DATA_BASE_PATH}/emdb/emdb{split}_lod_labels.npz'
    data_dir = f'{DATA_BASE_PATH}/emdb'

    ann = dict(np.load(emdb_label, allow_pickle=True))
    vitpose = np.load(f'{data_dir}/emdb{split}_vitpose.npy')

    bboxes = ann['boxes']
    imgnames = ann['imgnames']
    imgfiles = [f'{data_dir}/{name}' for name in imgnames]
    
    # 3PO Dense2D
    model_dkp = DKPModel('data/pretrain/encdec_Cond-ViT-Large-verts_595', device='cuda')
    dkp_ds = model_dkp.get_inference_dataset(imgfiles, bboxes, vitpose)
    dkp_dl = DataLoader(dkp_ds, batch_size=16, num_workers=16, shuffle=False)

    dkp_list = []
    for batch in tqdm(dkp_dl):
        ptimg, centers, scales, kpts = batch
        dkp = model_dkp.forward(ptimg.cuda(), centers, scales, kpts.cuda())
        dkp_list.append(dkp)

    dkp = np.concatenate(dkp_list, axis=0)

    # save
    savefile = f'{data_dir}/emdb{split}_dkp.npy'
    np.save(savefile, dkp)

    return


if __name__ == "__main__":
    main()