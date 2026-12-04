"""RGB-only official UniDepthV2 ViT-S inference, no calibration or GT."""
import os,sys
import numpy as np,torch,cv2
from locations import ROOT

def load_model():
    source=os.environ.get('UNIDEPTH_SOURCE',str(ROOT/'third_party/UniDepth'))
    sys.path.insert(0,source)
    from unidepth.models import UniDepthV2
    checkpoint=os.environ.get('UNIDEPTH_CHECKPOINT',str(ROOT/'checkpoints/unidepth-v2-vits14'))
    return UniDepthV2.from_pretrained(checkpoint).cuda().eval()

@torch.inference_mode()
def predict(model,rgb):
    x=torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).cuda()
    depth=model.infer(x)['depth'][0,0].float().cpu().numpy()
    if depth.shape!=(480,640):depth=cv2.resize(depth,(640,480),interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(depth).all() or (depth<=0).any():raise ValueError('Invalid UniDepthV2 output')
    return depth.astype(np.float32)
