import os
import torch
from .lod6_to_smplx import LOD2SMPLX
from configs.paths import CONVERTER_DIR

def get_lod2smplx(ckpt=None, device='cuda'):
    if ckpt is None:
        ckpt = os.path.join(CONVERTER_DIR, 'converter.pth.tar')
        
    ckpt = torch.load(ckpt, map_location='cpu')['model']

    model = LOD2SMPLX()
    model.load_state_dict(ckpt)
    model = model.to(device)
    _ = model.eval()
    return model