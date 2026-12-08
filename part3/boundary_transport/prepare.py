"""Prepare frozen base and GT-free boundary geometry; never reads GT depth."""
import os,json,time,importlib.util,argparse
from pathlib import Path
import numpy as np,h5py,cv2,torch
from core import WORK,ROOT,CODE
from locations import DATA,LABELS,raw_depth
from geometry import geometry
from semantics import native_slic,sam_partition,load_generator
s=importlib.util.spec_from_file_location('frozen_depth',CODE/'frozen_core.py');frozen=importlib.util.module_from_spec(s);s.loader.exec_module(frozen)
def context(rgb,coarse):
    color=rgb.reshape(-1,3).astype(np.float32)/255;ld=np.log(coarse.clip(.001));return np.r_[color.mean(0),color.std(0),ld.mean()/3,ld.std()/3,np.percentile(ld,[10,90])/3].astype(np.float32)
def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['all','train-dev'],default='all');args=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    cache=WORK/'cache';cache.mkdir(exist_ok=True);split=json.loads((WORK/'split.json').read_text());scale=json.loads((WORK/'scale_fit.json').read_text())['scale'];ids=split['train_ids']+split['val_ids']+(split['test_ids'] if args.split=='all' else [])
    model=frozen.Refiner().cuda().eval();model.load_state_dict(torch.load(WORK/'references/base_recurrent_13.pt',map_location='cpu',weights_only=True)['state_dict']);timings=[];parity=[];generator=None
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f,torch.inference_mode():
        for n,i in enumerate(ids):
            path=cache/f'{i:04d}.npz'
            if path.exists():continue
            rgb=f['images'][i].transpose(2,1,0).copy();t=time.perf_counter()
            raw=raw_depth(i);coarse=(raw*scale).astype(np.float32);r=torch.from_numpy(rgb.transpose(2,0,1)[None].astype(np.float32)/255).cuda();u=torch.from_numpy(coarse[None,None]).cuda();cx=torch.from_numpy(context(rgb,coarse)[None]).cuda();base=frozen.predict(model,r,u,cx,'recurrent',4)[0,0].cpu().numpy()
            label_path=LABELS/f'{i:04d}.npz'
            if label_path.exists():
                with np.load(label_path) as z:labels=z['sam_labels']
            else:
                if generator is None:generator=load_generator(ROOT)
                with torch.autocast('cuda',dtype=torch.float16):masks=generator.generate(rgb)
                labels,_,_=sam_partition(masks,native_slic(rgb,raw))
                LABELS.mkdir(parents=True,exist_ok=True);np.savez_compressed(label_path,sam_labels=labels)
            normal,full,sam,edge=geometry(base,labels)
            temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,base=base.astype(np.float32),normal=normal.astype(np.float16),gate_full=full.astype(np.float16),gate_sam=sam.astype(np.float16),sam_edge=edge.astype(np.uint8));temp.replace(path)
            timings.append(time.perf_counter()-t)
            if n%100==0:print('PREPARE',n+1,len(ids),'gate coverage',float((sam>0).mean()),flush=True)
    (WORK/'PREPARED.json').write_text(json.dumps({'images':len(ids),'GT_read':False,'base':'frozen recurrent_13, four steps, full strength','geometry':'predicted log jump>.03; band8px; max displacement4px; SAM proximity4px','median_prepare_seconds':float(np.median(timings)) if timings else None}));print('PREPARATION COMPLETE',flush=True)
if __name__=='__main__':main()
