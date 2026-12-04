"""Portable paths; generated caches never overwrite published checkpoints/results."""
import os
from pathlib import Path
import numpy as np
CODE=Path(__file__).resolve().parent
ROOT=CODE.parents[1]
WORK=Path(os.environ.get('PART3_WORK_DIR',ROOT/'outputs/part3')).expanduser().resolve()
DATA=Path(os.environ.get('NYU_DATA_DIR',ROOT/'data/nyu')).expanduser().resolve()
RAW=Path(os.environ.get('PART3_RAW_DIR',ROOT/'outputs/part3_raw')).expanduser().resolve()
LABELS=Path(os.environ.get('PART3_LABELS_DIR',WORK/'sam_labels')).expanduser().resolve()
SAM_SOURCE=Path(os.environ.get('SAM_SOURCE',ROOT/'third_party/segment-anything')).expanduser().resolve()
SAM_WEIGHT=Path(os.environ.get('SAM_WEIGHT',ROOT/'checkpoints/sam_vit_b_01ec64.pth')).expanduser().resolve()

def raw_depth(i):
    npy=RAW/f'{i:04d}.npy';npz=RAW/f'{i:04d}.npz'
    if npy.exists():depth=np.load(npy)
    elif npz.exists():
        with np.load(npz) as z:depth=z['u']
    else:raise FileNotFoundError(f'Missing raw UniDepthV2 prediction {npy}; run part3/predict_unidepth.py --split all or set PART3_RAW_DIR')
    if depth.shape!=(480,640) or not np.isfinite(depth).all() or (depth<=0).any():raise ValueError(f'Invalid raw metric depth for image{i}')
    return depth.astype(np.float32)
