"""GPU-resident base caches (RGB-only), then single-step TRAIN-only teachers."""
import argparse,json,time,hashlib
import numpy as np,h5py,torch
from efficient_model import *
from metrics import mask
from teacher import optimize,edge_distance
from teacher_batch import optimize_batch

def cache(kinds):
    split=json.loads((OLD/'split.json').read_text());ids=split['train_ids']+split['val_ids']+split['test_ids'];audit=[]
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for kind in kinds:
            model=Base(kind).cuda().eval();folder=WORK/f'base_{kind}';folder.mkdir(exist_ok=True);start=time.perf_counter()
            for j,i in enumerate(ids):
                path=folder/f'{i:04d}.npz'
                if path.exists():continue
                rgb=f['images'][i].transpose(2,1,0).copy()
                raw=raw_depth(i)
                r=torch.from_numpy(rgb.transpose(2,0,1)[None].astype(np.float32)/255).cuda();u=torch.from_numpy(raw[None,None]).cuda()
                with torch.no_grad():base=model(r,u)[0,0].cpu().numpy()
                np.savez_compressed(path,base=base)
                if kind=='four' and i in split['val_ids'][:4] and (OLD/'cache'/f'{i:04d}.npz').exists():
                    with np.load(OLD/'cache'/f'{i:04d}.npz') as z:reference=z['base']
                    audit.append({'id':i,'split':'development','max_base_difference_m':float(np.abs(base-reference).max()),'mean_base_difference_m':float(np.abs(base-reference).mean())})
                if j%200==0:print('BASE CACHE',kind,j+1,len(ids),'seconds',time.perf_counter()-start,flush=True)
    (WORK/'base_precision_audit.json').write_text(json.dumps(audit,indent=2));(WORK/'BASE_COMPLETE.json').write_text(json.dumps({'images_each':1449,'sources':kinds,'GT_read':False}));print('BASE CACHE COMPLETE',flush=True)

def teachers():
    ids=json.loads((OLD/'split.json').read_text())['train_ids'];folder=WORK/'single_teachers';folder.mkdir(exist_ok=True);start=time.perf_counter()
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        missing=[i for i in ids if not (folder/f'{i:04d}.npz').exists()]
        for j in range(0,len(missing),8):
            batch=missing[j:j+8];bases=[];gts=[];masks=[];distances=[]
            for i in batch:
                with np.load(WORK/'base_single'/f'{i:04d}.npz') as z:bases.append(z['base'][None])
                g=f['depths'][i].T.copy();m=mask(g);gts.append(g[None]);masks.append(m[None].astype(np.float32));distances.append(edge_distance(g,m)[None])
            base,gg,mm,dd=[torch.from_numpy(np.stack(a)).cuda() for a in [bases,gts,masks,distances]]
            normal,full=depth_geometry(base);state,value=optimize_batch(base,normal,full,gg,mm,dd,60)
            for k,i in enumerate(batch):np.savez_compressed(folder/f'{i:04d}.npz',state=state[k,0].cpu().numpy().astype(np.float16),objective=float(value[k]))
            if j%80==0:print('SINGLE TEACHER',len(ids)-len(missing)+j+len(batch),len(ids),'seconds',time.perf_counter()-start,flush=True)
    actual={int(p.stem) for p in folder.glob('*.npz')};assert actual==set(ids)
    (WORK/'TEACHERS_COMPLETE.json').write_text(json.dumps({'train_images':639,'test_GT_used':False,'optimizer':'same60step projectedAdam lr.08 as original'}));print('TEACHERS COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['cache','teachers'],nargs='?',default='cache');p.add_argument('--kinds',nargs='+',choices=['four','single'],default=['four']);args=p.parse_args();setup()
    cache(args.kinds) if args.stage=='cache' else teachers()
