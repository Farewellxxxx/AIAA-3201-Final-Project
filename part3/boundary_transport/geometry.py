"""All inference geometry uses RGB masks and frozen predicted depth only."""
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import find_boundaries
from core import BAND_PIXELS

def geometry(base,labels):
    ld=np.log(np.maximum(base,.001));dx=np.pad(np.abs(np.diff(ld,axis=1)),((0,0),(0,1)));dy=np.pad(np.abs(np.diff(ld,axis=0)),((0,1),(0,0)));edges=np.maximum(dx,dy)>.03
    edges[:8]=False;edges[-8:]=False;edges[:,:8]=False;edges[:,-8:]=False
    sam=find_boundaries(labels,mode='inner')
    if not edges.any():return np.zeros((2,*base.shape),np.float32),np.zeros(base.shape,np.float32),np.zeros(base.shape,np.float32),sam.astype(np.float32)
    dist,nearest=distance_transform_edt(~edges,return_indices=True);smooth=cv2.GaussianBlur(ld,(0,0),1);gy,gx=np.gradient(smooth);length=np.sqrt(gx*gx+gy*gy).clip(1e-6)
    normal=np.stack([(gx/length)[tuple(nearest)],(gy/length)[tuple(nearest)]],0).astype(np.float32)
    full=np.clip((BAND_PIXELS-dist)/2,0,1).astype(np.float32)
    ds=distance_transform_edt(~sam);consistent=(ds[tuple(nearest)]<=4).astype(np.float32)
    semantic=full*cv2.GaussianBlur(consistent,(0,0),.8)
    for gate in [full,semantic]:gate[:8]=0;gate[-8:]=0;gate[:,:8]=0;gate[:,-8:]=0
    return normal,full,semantic.astype(np.float32),sam.astype(np.float32)

def guided_filter(rgb,base,gate):
    image=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255;ld=np.log(np.maximum(base,.001));box=lambda a:cv2.boxFilter(a,-1,(9,9),normalize=True)
    mi=box(image);mp=box(ld);var=box(image*image)-mi*mi;cov=box(image*ld)-mi*mp;a=cov/(var+.001);b=mp-a*mi;q=box(a)*image+box(b)
    result=base*np.exp(gate*(q-ld));return np.where(gate>0,result,base).astype(np.float32)

def semantic_offset(base,normal,sam_edge):
    # Signed nearest-SAM offset evaluated at each pixel's nearest predicted depth edge.
    from core import MAX_PIXELS,CELL
    ld=np.log(base.clip(.001));dx=np.pad(np.abs(np.diff(ld,axis=1)),((0,0),(0,1)));dy=np.pad(np.abs(np.diff(ld,axis=0)),((0,1),(0,0)));e=np.maximum(dx,dy)>.03
    e[:8]=False;e[-8:]=False;e[:,:8]=False;e[:,-8:]=False
    if not e.any() or not sam_edge.any():return np.zeros((base.shape[0]//CELL,base.shape[1]//CELL),np.float32)
    _,near_depth=distance_transform_edt(~e,return_indices=True);_,near_sam=distance_transform_edt(~sam_edge.astype(bool),return_indices=True)
    y,x=near_depth;sy=near_sam[0,y,x];sx=near_sam[1,y,x];norm=normal/np.sqrt((normal*normal).sum(0,keepdims=True)).clip(1e-6)
    scalar=((x-sx)*norm[0]+(y-sy)*norm[1])/MAX_PIXELS
    scalar=scalar.clip(-1,1).astype(np.float32)
    return cv2.resize(scalar,(base.shape[1]//CELL,base.shape[0]//CELL),interpolation=cv2.INTER_AREA)
