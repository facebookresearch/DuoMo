import os
import sys
import cv2
import joblib
import tyro
import numpy as np
import contextlib
import torch
from tqdm import tqdm
from glob import glob
from torch.amp import autocast
from torch.utils.data import Dataset, DataLoader
from pytorch3d.transforms import axis_angle_to_matrix 

sys.path.append('.')
sys.path.append('src')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from smplx import SMPLXLayer as SMPLX
from src.utils.system_paths import DATA_BASE_PATH
from src.data.bedlan_feat_dataloader import BedlamDataset, get_T_w2c_from_wcparams, mid2featname

from pipeline.vitpose import ViTPose
from pipeline.dense2d import DKPModel
from pipeline.vitpose.imutils import boxes_2_cs, crop_pad_resize, keypoints_to_bbox
from pipeline.utils import compute_xyxy_bbox_torch, video2frames


with contextlib.redirect_stdout(None):
    smplx2lod6 = joblib.load(SMPLX2LOD).to_dense().cuda()


smplxs = {g:SMPLX(SMPLX_MODEL_DIR, gender=g, num_pca_comps=12).cuda() for g in ['neutral', 'male', 'female']}

def tt(ndarray):
    tensor = torch.from_numpy(ndarray).float()
    return tensor

def parse_opencv_xml(filename):
    """
    Parses an OpenCV XML file and returns the matrices as a dictionary of NumPy arrays.
    """
    # Create a FileStorage object for reading
    fs = cv2.FileStorage(filename, cv2.FILE_STORAGE_READ)
    
    data = {}
    
    # Get the top-level nodes
    # In this XML, they are 'CameraMatrix', 'Intrinsics', 'Distortion'
    for node_name in ['CameraMatrix', 'Intrinsics', 'Distortion']:
        # Get the node by its name
        node = fs.getNode(node_name)
        # Convert the node to a NumPy array using .mat()
        if not node.empty():
            data[node_name] = node.mat()
            
    # Release the file
    fs.release()
    
    return data


def main(s: int = None, 
         e: int = None):

    # vitpose & DKP
    vitpose = ViTPose(size='huge', pretrain=True).cuda()
    model_dkp = DKPModel('data/pretrain/encdec_Cond-ViT-Large-verts_595', device='cuda')

    # Rich
    os.makedirs(f'{DATA_BASE_PATH}/GVHMR/RICH/labels_lod6', exist_ok=True)
    ann_path = f'{DATA_BASE_PATH}/GVHMR/RICH/hmr4d_support/rich_test_labels.pt'
    ann = torch.load(ann_path)
    seqs = [k for k in ann]
    print('Running DKP on RICH ...')

    for seq in tqdm(seqs):
        seqdata = ann[seq]
        frame_id = seqdata['frame_id']
        cam_id = seq.split('_')[-1]
        scene = seq.split('/')[1].split('_')[0]

        imgfiles = sorted(glob(f'{DATA_BASE_PATH}/rich/{seq}/*.jpeg'))
        imgfiles = [imgfiles[i] for i in frame_id]

        camfile = f'{DATA_BASE_PATH}/rich/scan_calibration/{scene}/calibration/{int(cam_id):03d}.xml'
        camdata = parse_opencv_xml(camfile)
        cam_ext = torch.tensor(camdata['CameraMatrix']).float().cuda()
        cam_k = torch.tensor(camdata['Intrinsics']).float().cuda()

        gender = seqdata['gender']
        smplx_params = seqdata['gt_smplx_params']

        global_orient = smplx_params['global_orient'].unflatten(-1,(-1,3)).cuda()
        body_pose = smplx_params['body_pose'].unflatten(-1,(-1,3)).cuda()
        betas = smplx_params['betas'].cuda()
        transl = smplx_params['transl'].cuda()

        global_orient = axis_angle_to_matrix(global_orient)
        body_pose = axis_angle_to_matrix(body_pose)

        betas_out = smplxs[gender](betas=betas)
        betas_verts = betas_out.vertices.cpu()
        height = (betas_verts[:, :, 1].max(dim=1)[0] - 
                betas_verts[:, :, 1].min(dim=1)[0])

        smplx_out = smplxs[gender](global_orient=global_orient, body_pose=body_pose,
                                betas=betas, transl=transl)

        vm = smplx_out.vertices
        vm = smplx2lod6 @ vm

        R = cam_ext[...,:3, :3]
        T = cam_ext[...,:3, -1:]
        vc = vm @ R.mT + T.mT
        v2d = vc @ cam_k.mT
        v2d = v2d[...,:2] / v2d[...,-1:]
        v2d = v2d.cpu()

        # bboxes
        img = cv2.imread(imgfiles[0])
        bboxes = torch.stack([compute_xyxy_bbox_torch(p2d, img.shape[:2], 1.1) for p2d in v2d])

        # --- Dataloader for ViTPose
        dsvit = vitpose.get_inference_dataset(imgfiles, bboxes)
        dlvit = DataLoader(dsvit, batch_size=64, shuffle=False, num_workers=16)

        # --- Run ViTPose
        keypoints = []
        for batch in dlvit:
            crops, centers, scales = batch
            _, _, pred = vitpose.forward(crops.cuda(), 
                                centers.cuda(), 
                                scales.cuda()
                                )
            keypoints.extend(pred)

        keypoints = torch.stack(keypoints, dim=0)

        # --- Dataloader for DKP
        dkp_ds = model_dkp.get_inference_dataset(imgfiles, bboxes, keypoints)
        dkp_dl = DataLoader(dkp_ds, batch_size=16, num_workers=16, shuffle=False)

        # --- Run DKP
        dkp_list = []
        for batch in dkp_dl:
            ptimg, centers, scales, kpts = batch
            dkp = model_dkp.forward(ptimg.cuda(), centers, scales, kpts.cuda())
            dkp_list.append(dkp)

        dkp = np.concatenate(dkp_list, axis=0)
        dkp = torch.from_numpy(dkp)

        # --- Save LOD files
        proc_data = {}
        proc_data['height'] = height
        proc_data['vitpose'] = keypoints
        proc_data['lo6d_mesh2d'] = dkp
        proc_data['cam_k'] = cam_k.cpu()
        proc_data['cam_ext'] = cam_ext.cpu()

        seqname = seq.replace('/', '-')
        lod_file = f'{DATA_BASE_PATH}/GVHMR/RICH/labels_lod6/{seqname}.pt'
        torch.save(proc_data, lod_file)

    return

if __name__ == "__main__":
    tyro.cli(main)