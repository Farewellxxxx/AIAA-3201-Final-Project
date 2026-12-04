import numpy as np,cv2
from scipy.ndimage import binary_erosion,binary_dilation,distance_transform_edt
def mask(gt):
 m=np.zeros(gt.shape,bool);m[45:471,41:601]=True;return m&np.isfinite(gt)&(gt>.001)&(gt<10)
def hard_edge(d,m):
 l=np.log(np.maximum(d,.001));gx=np.pad(np.abs(np.diff(l,axis=1)),((0,0),(0,1)));gy=np.pad(np.abs(np.diff(l,axis=0)),((0,1),(0,0)))
 return (np.maximum(gx,gy)>.03)&binary_erosion(m,iterations=2)
def canny(d,m):
 lo,hi=np.percentile(d[m],[2,98]);q=(np.clip((d-lo)/max(hi-lo,1e-8),0,1)*255).astype(np.uint8)
 return (cv2.Canny(cv2.GaussianBlur(q,(5,5),1),40,80,L2gradient=True)>0)&binary_erosion(m,iterations=4)
def f1(ep,eg,tol=1):
 if not ep.any() and not eg.any():return 1.
 if not ep.any() or not eg.any():return 0.
 yy,xx=np.mgrid[-tol:tol+1,-tol:tol+1];st=(xx*xx+yy*yy)<=tol*tol
 p=float(binary_dilation(eg,structure=st)[ep].mean());r=float(binary_dilation(ep,structure=st)[eg].mean())
 return 2*p*r/max(p+r,1e-12)
def metric(p,g,m,eg,full=False):
 pp=np.clip(p,.001,10).astype(np.float64);gg=g.astype(np.float64);a=pp[m];b=gg[m];band=binary_dilation(eg,iterations=3)&m
 rel=np.abs(pp-gg)/np.maximum(gg,.001)
 out={'absrel':float(rel[m].mean()),'boundary_absrel':float(rel[band].mean()) if band.any() else 0.0,'hard_edge_f1':f1(hard_edge(p,m),eg,1)}
 if full:
  out.update(rmse=float(np.sqrt(np.mean((a-b)**2))),delta1=float(np.mean(np.maximum(a/b,b/a)<1.25)),canny_edge_f1=f1(canny(p,m),canny(g,m),2))
 return out
