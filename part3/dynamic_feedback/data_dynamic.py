"""Cached inference-only target edge vectors; original training labels unchanged."""
import json,os
import numpy as np,cv2,torch
from scipy.ndimage import distance_transform_edt
from model import WORK,OLD
from data import Development as PreviousDevelopment,DATA,cache_row

def edge_vectors(rgb,sam):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    rgb_edge=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),40,80,L2gradient=True)>0
    yy,xx=np.indices(sam.shape);out=[]
    for edge in (sam>0,rgb_edge):
        if edge.any():
            _,near=distance_transform_edt(~edge,return_indices=True)
            out.extend([(xx-near[1]).clip(-8,8),(yy-near[0]).clip(-8,8)])
        else:out.extend([np.full(sam.shape,8),np.full(sam.shape,8)])
    return np.stack(out).astype(np.int8)

def vectors_for(i,rgb,sam):
    path=WORK/'vectors'/f'{i:04d}.npz';path.parent.mkdir(exist_ok=True)
    if path.exists():
        with np.load(path) as z:return z['v']
    v=edge_vectors(rgb,sam);temp=path.with_name(path.stem+f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(temp,v=v);temp.replace(path);return v

class Development(PreviousDevelopment):
    def __init__(self,smoke=False):
        super().__init__(smoke);self.vectors={}
        for n,(i,row) in enumerate(self.rows.items()):
            self.vectors[i]=vectors_for(i,row[0],row[3]['sam_edge'])
            if n%200==0:print('VECTORS',n+1,flush=True)
    def batch(self,ids=None,batch=8,random_crop=True,use_sam=True):
        if ids is None:ids=self.rng.choice(self.train_ids,batch)
        # Replay identical crop/flip choices without altering original data loader.
        before=self.rng.bit_generator.state
        result=super().batch(ids=ids,random_crop=random_crop,use_sam=use_sam)
        after=self.rng.bit_generator.state;self.rng.bit_generator.state=before;vs=[]
        for i in ids:
            pts=self.rows[int(i)][-1]
            if random_crop:
                if len(pts) and self.rng.random()<.75:
                    y,x=pts[self.rng.integers(len(pts))];y=int(np.clip((y-96)//4,0,72))*4;x=int(np.clip((x-128)//4,0,96))*4
                else:y=int(self.rng.integers(73))*4;x=int(self.rng.integers(97))*4
                v=self.vectors[int(i)][:,y:y+192,x:x+256].copy()
            else:v=self.vectors[int(i)].copy()
            if random_crop and self.rng.random()<.5:
                v=v[...,::-1].copy();v[[0,2]]*=-1
            vs.append(v)
        self.rng.bit_generator.state=after
        return result+[torch.from_numpy(np.stack(vs).astype(np.float32)).cuda()]
