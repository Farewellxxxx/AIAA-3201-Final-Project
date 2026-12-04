"""Same SAM mask merging and GT-free SLIC fallback as the preserved experiment."""
import numpy as np,cv2
from scipy.ndimage import label
from skimage.segmentation import slic

def native_slic(rgb,u):
 small=cv2.resize(rgb,(320,240),interpolation=cv2.INTER_AREA).astype(np.float32)/255
 z=cv2.resize(np.log(u),(320,240));lo,hi=np.percentile(z,[2,98]);z=np.clip((z-lo)/max(hi-lo,.01),0,1)
 feat=np.concatenate([small,.5*z[:,:,None]],-1)
 seg=slic(feat,n_segments=120,compactness=.1,sigma=1,convert2lab=False,start_label=0,channel_axis=-1)
 return cv2.resize(seg.astype(np.float32),(640,480),interpolation=cv2.INTER_NEAREST).astype(np.uint16)

def sam_partition(masks,fallback):
 out=np.full(fallback.shape,-1,np.int32);idx=0;accepted=0
 # Smaller reliable masks retain fine parts instead of being overwritten by large masks.
 for ann in sorted(masks,key=lambda a:(a['area'],-a['predicted_iou'])):
  if ann['area']<128 or ann['area']>.9*out.size:continue
  remain=ann['segmentation']&(out<0)
  if remain.sum()<64:continue
  components,n=label(remain)
  for j in range(1,n+1):
   part=components==j
   if part.sum()<32:continue
   out[part]=idx;idx+=1
  accepted+=1
 coverage=float((out>=0).mean())
 for v in np.unique(fallback):
  rest=(fallback==v)&(out<0)
  if not rest.any():continue
  components,n=label(rest)
  for j in range(1,n+1):out[components==j]=idx;idx+=1
 assert (out>=0).all()
 return out.astype(np.uint16),accepted,coverage

def load_generator(root):
    import sys
    from locations import SAM_SOURCE,SAM_WEIGHT
    sys.path.insert(0,str(SAM_SOURCE))
    from segment_anything import sam_model_registry,SamAutomaticMaskGenerator
    sam=sam_model_registry['vit_b'](checkpoint=str(SAM_WEIGHT)).cuda().eval()
    return SamAutomaticMaskGenerator(sam,points_per_side=16,points_per_batch=64,pred_iou_thresh=.88,stability_score_thresh=.92,crop_n_layers=0,box_nms_thresh=.7,min_mask_region_area=0)
