import os,json,time
from pathlib import Path
import numpy as np,h5py,torch
from scipy.ndimage import distance_transform_edt
from core import WORK,CELL
from metrics import mask,canny
from geometry import semantic_offset
from locations import DATA

def cache_row(i):
    with np.load(WORK/'cache'/f'{i:04d}.npz') as z:row={k:z[k] for k in z.files}
    folder=WORK/'offset_cache';folder.mkdir(exist_ok=True);path=folder/f'{i:04d}.npy'
    if path.exists():offset=np.load(path)
    else:
        offset=semantic_offset(row['base'],row['normal'].astype(np.float32),row['sam_edge']);np.save(path,offset.astype(np.float16))
    row['offset']=offset.astype(np.float16);return row
class Development:
    def __init__(self,smoke=False):
        split=json.loads((WORK/'split.json').read_text());self.train_ids=split['train_ids'];self.val_ids=split['val_ids'];self.rng=np.random.default_rng(13);self.rows={}
        if smoke:self.train_ids=self.train_ids[:6];self.val_ids=self.val_ids[:4]
        with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
            for n,i in enumerate(self.train_ids+self.val_ids):
                if not (WORK/'cache'/f'{i:04d}.npz').exists():raise FileNotFoundError('Run part3/run.py prepare before training')
                z=cache_row(i);rgb=f['images'][i].transpose(2,1,0).copy();g=f['depths'][i].T.copy();m=mask(g);edge=canny(g,m);dist=(distance_transform_edt(~edge).clip(0,8)/8).astype(np.float16)
                path=WORK/'teachers'/f'{i:04d}.npz'
                if i in self.train_ids:
                    if not path.exists():raise FileNotFoundError('Run part3/run.py teacher train before training')
                    with np.load(path) as a:target=a['state']
                else:target=np.zeros((120,160),np.float16)
                pts=np.argwhere(z['gate_full']>.5)[::16];self.rows[i]=(rgb,g,m,z,target,dist,pts)
                if n%100==0:print('LOADED',n+1,flush=True)
        self.panel_ids=np.array(self.val_ids)[np.linspace(0,len(self.val_ids)-1,min(24,len(self.val_ids)),dtype=int)]
    def batch(self,ids=None,batch=8,random_crop=True,use_sam=True):
        if ids is None:ids=self.rng.choice(self.train_ids,batch)
        arrays=[[] for _ in range(10)]
        for i in ids:
            rgb,g,m,z,target,dist,pts=self.rows[int(i)]
            if random_crop:
                if len(pts) and self.rng.random()<.75:y,x=pts[self.rng.integers(len(pts))];y=int(np.clip((y-96)//4,0,72))*4;x=int(np.clip((x-128)//4,0,96))*4
                else:y=int(self.rng.integers(73))*4;x=int(self.rng.integers(97))*4
                sl=(slice(y,y+192),slice(x,x+256));small=(slice(y//4,y//4+48),slice(x//4,x//4+64))
            else:sl=(slice(None),slice(None));small=sl
            gate=z['gate_sam' if use_sam else 'gate_full'];normal=z['normal'][:,sl[0],sl[1]].astype(np.float32)
            values=[rgb[sl].transpose(2,0,1).astype(np.float32)/255,z['base'][sl][None],g[sl][None],m[sl][None],normal,gate[sl][None],z['sam_edge'][sl][None],z['offset'][small][None],target[small][None],dist[sl][None]]
            flip=random_crop and self.rng.random()<.5;values=[(v[...,::-1] if flip else v).copy() for v in values]
            if flip:values[4][0]*=-1
            if random_crop:
                values[3][:,:8]=False;values[3][:,-8:]=False;values[3][:,:,:8]=False;values[3][:,:,-8:]=False
            for a,v in zip(arrays,values):a.append(v)
        return [torch.from_numpy(np.stack(a).astype(np.float32)).cuda() for a in arrays]
