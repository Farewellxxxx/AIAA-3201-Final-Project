"""Freeze dev settings before654-image test; include CPU/GPU paired ablation."""
import argparse,csv,json,hashlib,time
import numpy as np,h5py,torch
from efficient_model import *
from train_efficient import cost
from scoring import FrameMetrics
from diagnostics import BoundaryMetrics
from course_protocol import nyu_metrics

def mean(rows):return {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='id'}
def writecsv(path,rows):
    with path.open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def tensors(f,i,kind,geometry='gpu'):
    rgb=f['images'][i].transpose(2,1,0).copy()
    with np.load(WORK/f'base_{kind}'/f'{i:04d}.npz') as z:base=z['base']
    r=torch.from_numpy(rgb.transpose(2,0,1)[None].astype(np.float32)/255).cuda();b=torch.from_numpy(base[None,None]).cuda()
    if geometry=='gpu':n,g=depth_geometry(b)
    else:
        nn,gg=cpu_geometry(base);n=torch.from_numpy(nn[None]).cuda();g=torch.from_numpy(gg[None,None]).cuda()
    return r,b,n,g,rgb,base

def load(kind,seed):
    m=old.Transport().cuda().eval();ck=torch.load(WORK/'models'/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True);m.load_state_dict(ck['state_dict']);return m,ck

@torch.no_grad()
def dev(kinds):
    assert (WORK/'TRAINING_COMPLETE.json').exists() or (WORK/'PUBLISHED_WEIGHTS.json').exists();out=WORK/'evaluation';out.mkdir(exist_ok=True)
    ids=json.loads((OLD/'split.json').read_text())['val_ids'];student=Student().cuda().eval();student.load_state_dict(torch.load(WORK/'models/student.pt',map_location='cpu',weights_only=True)['state_dict']);selection={'methods':{},'test_GT_read':False,'alpha_candidates':[0.,.25,.5,1.],'NFE':1}
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for kind in kinds:
            # Preserve upstream choices: accuracy guard is relative to each source base.
            base_rows=[]
            for i in ids:
                with np.load(WORK/f'base_{kind}'/f'{i:04d}.npz') as z:base=z['base']
                base_rows.append(FrameMetrics(f['depths'][i].T.copy()).score(base))
            baseline=mean(base_rows);selection[kind+'_base']=baseline
            for seed in [13,37,73]:
                name=f'{kind}_{seed}';record=out/f'dev_{name}.json'
                if record.exists():selection['methods'][name]=json.loads(record.read_text());continue
                model,ck=load(kind,seed);rows={a:[] for a in [0.,.25,.5,1.]}
                for j,i in enumerate(ids):
                    r,b,n,g,rgb,base=tensors(f,i,kind);q=student(r,b);c,gate=distilled_condition(r,b,n,g,q);a=model(c,torch.zeros_like(c[:,:1]),0.);scorer=FrameMetrics(f['depths'][i].T.copy())
                    for alpha in rows:
                        p,_=old.render(b,n,gate,a*alpha);rows[alpha].append(scorer.score(p[0,0].cpu().numpy()))
                stats={str(a):mean(rr) for a,rr in rows.items()};allowed=[]
                for a in rows:
                    v=stats[str(a)]
                    if v['absrel']<=baseline['absrel']*1.005 and v['rmse']<=baseline['rmse']*1.005 and v['delta1']>=baseline['delta1']-.001:allowed.append((cost(v),a))
                _,alpha=min(allowed);item={'alpha':alpha,'NFE':1,'checkpoint_step':ck['step'],'all_strengths':stats};record.write_text(json.dumps(item,indent=2));selection['methods'][name]=item;print('SELECT',name,alpha,stats[str(alpha)],flush=True)
    (out/'selection_frozen.json').write_text(json.dumps(selection,indent=2));print('DEVELOPMENT COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kinds',nargs='+',choices=['four','single'],default=['four']);args=p.parse_args();setup();dev(args.kinds)
