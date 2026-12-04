"""Course metrics plus local, explicitly defined boundary diagnostics."""
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt,binary_dilation,binary_erosion
from scoring import FrameMetrics
from metrics import canny
class BoundaryMetrics(FrameMetrics):
    def __init__(self,g,rgb,base):
        super().__init__(g);self.base=base;self.gt_distance=distance_transform_edt(~self.canny_gt).clip(0,10)
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);texture=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),40,80,L2gradient=True)>0
        self.texture=binary_dilation(texture,iterations=2)&~binary_dilation(self.canny_gt,iterations=4)&binary_erosion(self.m,iterations=4)
    def score(self,p,gate=None,displacement=None):
        out=super().score(p);e=canny(p,self.m);pd=distance_transform_edt(~e).clip(0,10)
        out['edge_accuracy_px']=float(self.gt_distance[e].mean()) if e.any() else 10.
        out['edge_completeness_px']=float(pd[self.canny_gt].mean()) if self.canny_gt.any() else 0.
        out['RGB_only_false_edge_fraction']=float(self.texture[e].mean()) if e.any() else 0.
        if gate is None:gate=np.zeros_like(p)
        protected=(gate==0)&self.m;active=(gate>0)&self.m;change=np.abs(p-self.base)
        out['protected_max_change_m']=float(change[protected].max()) if protected.any() else 0.
        out['protected_mean_change_m']=float(change[protected].mean()) if protected.any() else 0.
        out['protected_fraction']=float(protected[self.m].mean());out['changed_fraction']=float((change[self.m]>1e-6).mean())
        if displacement is not None:
            mag=np.sqrt((displacement*displacement).sum(0));ux,uy=displacement;ux_y,ux_x=np.gradient(ux);uy_y,uy_x=np.gradient(uy);jac=(1+ux_x)*(1+uy_y)-ux_y*uy_x
            out['mean_displacement_px']=float(mag[active].mean()) if active.any() else 0.;out['max_displacement_px']=float(mag.max());out['fold_fraction']=float((jac[active]<=0).mean()) if active.any() else 0.
        else:out.update(mean_displacement_px=0.,max_displacement_px=0.,fold_fraction=0.)
        return out
