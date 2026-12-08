"""Explicit train/dev data; SAM labels never required at learned inference."""
import json,time
import numpy as np,h5py,torch,cv2
from scipy.ndimage import distance_transform_edt
from efficient_model import *
from metrics import mask,canny
from data import cache_row

class Development:
    def __init__(self,kind='four',smoke=False):
        split=json.loads((OLD/'split.json').read_text());self.train_ids=split['train_ids'];self.val_ids=split['val_ids'];self.rows={};self.rng=np.random.default_rng(13);self.kind=kind
        if smoke:self.train_ids=self.train_ids[:6];self.val_ids=self.val_ids[:4]
        with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
            for j,i in enumerate(self.train_ids+self.val_ids):
                rgb=f['images'][i].transpose(2,1,0).copy();g=f['depths'][i].T.copy();m=mask(g)
                with np.load(WORK/f'base_{kind}'/f'{i:04d}.npz') as z:base=z['base']
                z=cache_row(i)
                samedge=z['sam_edge'].astype(np.float32);samgate=z['gate_sam'].astype(np.float32);originalfull=z['gate_full'].astype(np.float32)
                edgeq=cv2.resize(samedge,(160,120),interpolation=cv2.INTER_AREA)
                support=cv2.resize(samgate,(160,120),interpolation=cv2.INTER_AREA)/cv2.resize(originalfull,(160,120),interpolation=cv2.INTER_AREA).clip(1e-5)
                offset=z['offset'].astype(np.float32)
                teacher=np.stack([edgeq,support.clip(0,1),offset]).astype(np.float16)
                b=torch.from_numpy(base[None,None]).cuda();normal,full=depth_geometry(b);normal=normal[0].cpu().numpy().astype(np.float16);full=full[0,0].cpu().numpy().astype(np.float16)
                path=(OLD/'teachers' if kind=='four' else WORK/'single_teachers')/f'{i:04d}.npz'
                if i in self.train_ids:
                    with np.load(path) as z:target=z['state']
                else:target=np.zeros((120,160),np.float16)
                distance=(distance_transform_edt(~canny(g,m)).clip(0,8)/8).astype(np.float16);pts=np.argwhere(full>.5)[::16]
                self.rows[i]=(rgb,base,g,m,normal,full,teacher,target,distance,pts)
                if j%150==0:print('LOADED',kind,j+1,flush=True)
        self.panel_ids=np.array(self.val_ids)[np.linspace(0,len(self.val_ids)-1,min(24,len(self.val_ids)),dtype=int)]
    def batch(self,ids=None,batch=8,crop=True):
        if ids is None:ids=self.rng.choice(self.train_ids,batch)
        arrays=[[] for _ in range(9)]
        for i in ids:
            rgb,base,g,m,n,full,teacher,target,distance,pts=self.rows[int(i)]
            if crop:
                if len(pts) and self.rng.random()<.75:
                    y,x=pts[self.rng.integers(len(pts))];y=int(np.clip((y-96)//4,0,72))*4;x=int(np.clip((x-128)//4,0,96))*4
                else:y=int(self.rng.integers(73))*4;x=int(self.rng.integers(97))*4
                sl=(slice(y,y+192),slice(x,x+256));small=(slice(y//4,y//4+48),slice(x//4,x//4+64))
            else:sl=(slice(None),slice(None));small=sl
            vals=[rgb[sl].transpose(2,0,1).astype(np.float32)/255,base[sl][None],g[sl][None],m[sl][None],n[:,sl[0],sl[1]],full[sl][None],teacher[:,small[0],small[1]],target[small][None],distance[sl][None]]
            flip=crop and self.rng.random()<.5;vals=[(v[...,::-1] if flip else v).copy() for v in vals]
            if flip:vals[4][0]*=-1
            if crop:
                vals[3][:,:8]=False;vals[3][:,-8:]=False;vals[3][:,:,:8]=False;vals[3][:,:,-8:]=False
            for a,v in zip(arrays,vals):a.append(v)
        return [torch.from_numpy(np.stack(a).astype(np.float32)).cuda() for a in arrays]
