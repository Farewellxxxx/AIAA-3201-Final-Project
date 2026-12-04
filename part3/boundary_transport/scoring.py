"""Same diagnostic metrics as previous experiments, caching GT-only operations."""
import numpy as np
from scipy.ndimage import binary_dilation
from metrics import mask,hard_edge,canny,f1
class FrameMetrics:
    def __init__(self,g):
        self.g=g;self.gg=g.astype(np.float64);self.m=mask(g);self.eg=hard_edge(g,self.m)
        self.band=binary_dilation(self.eg,iterations=3)&self.m;self.canny_gt=canny(g,self.m)
    def score(self,p):
        pp=np.clip(p,.001,10).astype(np.float64);a=pp[self.m];b=self.gg[self.m]
        rel=np.abs(pp-self.gg)/np.maximum(self.gg,.001)
        return {'absrel':float(rel[self.m].mean()),'rmse':float(np.sqrt(np.mean((a-b)**2))),'delta1':float(np.mean(np.maximum(a/b,b/a)<1.25)),
                'boundary_absrel':float(rel[self.band].mean()) if self.band.any() else 0.,'hard_edge_f1':f1(hard_edge(p,self.m),self.eg,1),'canny_edge_f1':f1(canny(p,self.m),self.canny_gt,2)}
