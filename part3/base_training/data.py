"""Training/development loading and RGB/prediction-only global conditioning."""
import json,os
from pathlib import Path
import numpy as np,h5py,torch
from core import WORK,ROOT
from metrics import mask,hard_edge
import sys
sys.path.insert(0,str(ROOT/'part3/boundary_transport'))
from locations import DATA,raw_depth

def global_context(rgb,coarse):
    color=rgb.reshape(-1,3).astype(np.float32)/255
    log=np.log(np.maximum(coarse,.001))
    return np.r_[color.mean(0),color.std(0),log.mean()/3,log.std()/3,np.percentile(log,[10,90])/3].astype(np.float32)

def load_row(f,i,scale):
    rgb=f['images'][i].transpose(2,1,0).copy()
    raw=raw_depth(i)
    coarse=(raw*scale).astype(np.float32)
    g=f['depths'][i].T.copy();m=mask(g)
    return rgb,coarse,g,m,global_context(rgb,coarse)

class Development:
    def __init__(self,smoke=False):
        split=json.loads((WORK/'split.json').read_text());self.train_ids=split['train_ids'];self.val_ids=split['val_ids']
        if smoke:self.train_ids=self.train_ids[:6];self.val_ids=self.val_ids[:4]
        self.rows={};self.rng=np.random.default_rng(13)
        fit=json.loads((WORK/'scale_fit.json').read_text());self.scale=fit['scale']
        with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
            for n,i in enumerate(self.train_ids+self.val_ids):
                row=load_row(f,i,self.scale);pts=np.argwhere(hard_edge(row[2],row[3]))[::8]
                self.rows[i]=(*row,pts)
                if n%100==0:print('loaded development',n+1,flush=True)
        self.panel_ids=np.array(self.val_ids)[np.linspace(0,len(self.val_ids)-1,min(24,len(self.val_ids)),dtype=int)]
    def batch(self,ids=None,random_crop=True,batch=8):
        if ids is None:ids=self.rng.choice(self.train_ids,batch)
        arrays=[[] for _ in range(5)]
        for i in ids:
            rgb,u,g,m,ctx,pts=self.rows[int(i)]
            if random_crop:
                if len(pts) and self.rng.random()<.5:
                    y,x=pts[self.rng.integers(len(pts))];y=int(np.clip(y-96,0,288));x=int(np.clip(x-128,0,384))
                else:y=int(self.rng.integers(289));x=int(self.rng.integers(385))
                sl=(slice(y,y+192),slice(x,x+256))
            else:sl=(slice(None),slice(None))
            vals=[rgb[sl].transpose(2,0,1).astype(np.float32)/255,u[sl][None],g[sl][None],m[sl][None]]
            flip=random_crop and self.rng.random()<.5
            vals=[(v[...,::-1] if flip else v).copy() for v in vals]
            if random_crop:
                vals[3][:,:4]=False;vals[3][:,-4:]=False;vals[3][:,:,:4]=False;vals[3][:,:,-4:]=False
            vals.append(ctx)
            for a,v in zip(arrays,vals):a.append(v)
        return [torch.from_numpy(np.stack(a).astype(np.float32)).cuda() for a in arrays]
