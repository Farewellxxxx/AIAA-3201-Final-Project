"""Development-only choices, then frozen NYU comparison of geometric repair methods."""
import argparse,json,csv,time,hashlib
import numpy as np,h5py,torch,cv2
from core import *
from data import DATA,cache_row
from train import JOBS,specification,cost
from geometry import guided_filter
from diagnostics import BoundaryMetrics
from course_protocol import nyu_metrics
ALPHAS=(0.,.25,.5,1.)
def mean(rows):return {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='id'}
def writecsv(path,rows):
    with path.open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(role,seed):
    model=Transport().cuda().eval();ck=torch.load(WORK/'models'/f'{role}_{seed}.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['state_dict']);return model,ck

def inputs(f,i,use_sam):
    z=cache_row(i);rgb=f['images'][i].transpose(2,1,0).copy();base=z['base'];gate=z['gate_sam' if use_sam else 'gate_full'].astype(np.float32)
    arrays=[rgb.transpose(2,0,1).astype(np.float32)/255,base[None],z['normal'].astype(np.float32),gate[None],z['sam_edge'][None].astype(np.float32),z['offset'][None].astype(np.float32)]
    values=[torch.from_numpy(a[None]).cuda() for a in arrays];return values,z,rgb,gate

def sample_state(model,spec,vals,n):
    rgb,base,normal,gate,edge,offset=vals;c=condition(rgb,base,normal,gate,edge,offset,spec['sam']);return infer(model,c,spec['kind'],n)
def apply_state(vals,state,alpha):
    rgb,base,normal,gate,edge,offset=vals;p,disp=render(base,normal,gate,state*alpha);return p[0,0].cpu().numpy(),disp[0].cpu().numpy()
def eligible(row,base):return row['absrel']<=base['absrel']*1.005 and row['rmse']<=base['rmse']*1.005 and row['delta1']>=base['delta1']-.001

@torch.no_grad()
def dev():
    assert (WORK/'TRAINING_COMPLETE.json').exists() or (WORK/'PUBLISHED_WEIGHTS.json').exists();out=WORK/'evaluation';out.mkdir(exist_ok=True);ids=json.loads((WORK/'split.json').read_text())['val_ids'];base_rows=[]
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for i in ids:
            with np.load(WORK/'cache'/f'{i:04d}.npz') as z:b=z['base']
            g=f['depths'][i].T.copy();rgb=f['images'][i].transpose(2,1,0).copy();base_rows.append(BoundaryMetrics(g,rgb,b).score(b))
        baseline=mean(base_rows);selection={'base':baseline,'methods':{},'test_GT_read':False,'alphas':ALPHAS}
        methods=[('guided',None),('snap',None)]+JOBS
        for role,seed in methods:
            name=role if seed is None else f'{role}_{seed}';path=out/f'dev_{name}.json'
            if path.exists():selection['methods'][name]=json.loads(path.read_text());continue
            spec=specification(role) if seed is not None else {'sam':True,'kind':'reg'};model,ck=load(role,seed) if seed is not None else (None,None)
            nfes=(1,) if spec['kind']=='reg' else STEPS;rows={n:{a:[] for a in ALPHAS} for n in nfes};started=time.perf_counter()
            for j,i in enumerate(ids):
                vals,z,rgb,gate=inputs(f,i,spec['sam']);g=f['depths'][i].T.copy();scorer=BoundaryMetrics(g,rgb,z['base'])
                if role=='guided':filtered=guided_filter(rgb,z['base'],gate)
                for n in nfes:
                    if role=='snap':state=vals[-1]
                    elif model is not None:state=sample_state(model,spec,vals,n)
                    for a in ALPHAS:
                        if role=='guided':
                            p=z['base']*np.exp(a*np.log(filtered/z['base']));p=np.where(gate>0,p,z['base']);disp=None
                        else:p,disp=apply_state(vals,state,a)
                        rows[n][a].append(scorer.score(p,gate,disp))
                if j%50==0:print('dev',name,j,flush=True)
            stats={str(n):{str(a):mean(rr) for a,rr in aa.items()} for n,aa in rows.items()};candidates=[];per_nfe={}
            for n in nfes:
                allowed=[]
                for a in ALPHAS:
                    r=stats[str(n)][str(a)]
                    if eligible(r,baseline):allowed.append((cost(r),a));candidates.append((cost(r),n,a))
                per_nfe[str(n)]=min(allowed)[1]
            _,n,a=min(candidates);record={'steps':n,'alpha':a,'alpha_by_nfe':per_nfe,'all_strengths':stats,'checkpoint_step':ck['step'] if ck else None,'seconds':time.perf_counter()-started};path.write_text(json.dumps(record,indent=2));selection['methods'][name]=record;print('SELECT',name,n,a,stats[str(n)][str(a)]['canny_edge_f1'],flush=True)
    (out/'selection_frozen.json').write_text(json.dumps(selection,indent=2));print('ALL SETTINGS FROZEN',flush=True)


if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    dev()
