"""Small-data coarse-to-fine study: all selection uses the existing development split."""
import argparse,json,time,hashlib
import numpy as np,h5py,cv2,torch
from core import *
from data import Development,DATA
from metrics import mask,hard_edge,metric
from locations import raw_depth

def fit_scale():
    split=json.loads((WORK/'split.json').read_text());rng=np.random.default_rng(20261204);ratios=[];weights=[]
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for i in split['train_ids']:
            u=raw_depth(i);g=f['depths'][i].T.copy();m=mask(g)
            a=u[m].astype(np.float64);b=g[m].astype(np.float64);ix=rng.choice(len(a),min(2048,len(a)),replace=False)
            ratios.append(b[ix]/a[ix]);weights.append(a[ix]/b[ix]/len(ix))
    values=np.concatenate(ratios);weight=np.concatenate(weights);order=np.argsort(values);cum=np.cumsum(weight[order]);scale=float(values[order[np.searchsorted(cum,cum[-1]/2)]])
    out={'scale':scale,'fit_ids':split['train_ids'],'pixels':len(values),'method':'weighted median minimizing sampled per-image AbsRel, 2048 train pixels/image, seed20261204','test_GT_used_for_fit':False}
    (WORK/'scale_fit.json').write_text(json.dumps(out,indent=2));print('TRAIN-ONLY SCALE',scale,flush=True)
    return scale

def cost(m):
    return m['absrel']+.4*m['boundary_absrel']-.05*m['canny_edge_f1']

@torch.no_grad()
def score(model,data,kind):
    model.eval();rows=[]
    for i in data.panel_ids:
        rgb,u,g,m,ctx=data.batch(ids=[i],random_crop=False)
        p=predict(model,rgb,u,ctx,kind,steps=1 if kind=='reg' else 4)[0,0].cpu().numpy()
        gg=g[0,0].cpu().numpy();mm=m[0,0].cpu().numpy().astype(bool)
        rows.append(metric(p,gg,mm,hard_edge(gg,mm),True))
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    assert np.isfinite(list(means.values())).all()
    model.train();return cost(means),means

def save(model,name,step,dev,metrics,path=None):
    torch.save({'state_dict':model.state_dict(),'step':step,'panel_cost':dev,'panel_metrics':metrics,'kind':name.rsplit('_',1)[0],'seed':int(name.rsplit('_',1)[1])},path or WORK/'models'/f'{name}.pt')

def fit(data,kind,seed,steps):
    name=f'{kind}_{seed}'
    if (WORK/'logs'/f'{name}.json').exists():print('RESUME completed',name,flush=True);return
    torch.manual_seed(seed);data.rng=np.random.default_rng(seed);model=Refiner().cuda();initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    initial_sha=hashlib.sha256(b''.join(v.numpy().tobytes() for v in initial.values())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    best,met=score(model,data,kind);save(model,name,0,best,met);trace=[];started=time.perf_counter()
    for step in range(1,steps+1):
        rgb,u,g,m,ctx=data.batch();loss=supervised(model,rgb,u,g,m,ctx,kind)
        assert torch.isfinite(loss), (name,step)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if step%500==0 or step==steps:
            value,met=score(model,data,kind)
            row={'step':step,'loss':float(loss.detach()),'panel_cost':value,'panel_metrics':met,'seconds':time.perf_counter()-started};trace.append(row);print(name,row,flush=True)
            save(model,name,step,value,met,WORK/'checkpoints'/f'{name}_{step:04d}.pt')
            if value<best:best=value;save(model,name,step,value,met)
    save(model,name,steps,value,met,WORK/'models'/f'{name}_last.pt')
    (WORK/'logs'/f'{name}.json').write_text(json.dumps({'initial_sha256':initial_sha,'trace':trace},indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--steps',type=int,default=3000);a=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    for folder in ['models','logs','checkpoints']:(WORK/folder).mkdir(exist_ok=True)
    if not (WORK/'scale_fit.json').exists():fit_scale()
    config={'task':'Conditional transport from coarse log metric depth to fine log metric depth','train_images':639,'development_images':156,'test_images':654,'model_parameters':sum(p.numel() for p in Refiner().parameters()),'architecture':'4-level convolutional UNet16/32/64/96, RGB/coarse-depth gradients, full-image RGB/depth statistics at bottleneck, no spatial normalization','initialization':'identity via zero output; unused state/time input weights zero; identical initialization across algorithms within seed','seeds':list(SEEDS),'training_jobs':[['reg',s] for s in SEEDS]+[['fm',s] for s in SEEDS]+[['recurrent',13]],'updates':a.steps,'batch':8,'crop':[192,256],'lr':1e-4,'optimizer':'AdamW wd1e-4, gradient clip1','source':'log calibrated UniDepth + sigma*Gaussian; sigma drawn uniformly from [0,.02,.06]','time':'20% t=0, 80% Uniform[0,1]','fm_target':'x1-x0; squared velocity error plus endpoint depth/edge supervision','geometry_weights':{'relative_error':1.,'boundary_relative_error':.25,'signed_log_gradient_error':.15},'inference':'FP32 deterministic Euler ODE from source mean, no SDE and no candidate averaging; probabilistic calibration is not claimed','NFE_candidates':[1,2,4],'inference_strengths':[0,.25,.5,1],'strength_scope':'only learned log correction beyond the fixed training-only calibration; alpha0 returns calibrated UniDepth','checkpoint_selection':'24 fixed full-resolution dev frames, cost AbsRel+.4boundaryAbsRel-.05CannyF1, fixed4NFE for FM/recurrent','final_selection':'all156dev; same cost; eligible AbsRel<=calibrated baseline*1.005 and CannyF1>=calibrated baseline-.002; tie favors lower NFE then lower alpha','primary_seed':13,'replication_seeds':[37,73],'recurrent_control':'4 actual model states per update, stop-gradient between stages; same parameter updates, approximately4x training forwards; no FM interpolation','data_augmentation':'random crops, half GT-boundary-centered on train only, horizontal flips; no new independent scenes','removed_components':['SAM','DepthFM','GRPO','high-pass restriction','40% uncertainty gate'],'legacy_comparison':'Previous SAM/FM pipeline is preserved unchanged. Cross-pipeline differences include architecture, gates, initialization, calibration and training budget; not a single-factor SAM ablation.','test_disclosure':'Existing NYU test results were inspected repeatedly before this study. No new settings use test feedback; results remain exploratory.'}
    if not a.smoke:(WORK/'config.json').write_text(json.dumps(config,indent=2))
    data=Development(a.smoke)
    if a.smoke:
        for kind in ['reg','fm','recurrent']:
            torch.manual_seed(13);model=Refiner().cuda();batch=data.batch(batch=2);loss=supervised(model,*batch,kind);loss.backward();v,met=score(model,data,kind);print('SMOKE',kind,float(loss.detach()),v,flush=True)
        return
    for kind,seed in config['training_jobs']:fit(data,kind,seed,a.steps)
    (WORK/'TRAINING_COMPLETE.json').write_text(json.dumps({'jobs':config['training_jobs'],'test_GT_read':False}));print('TRAINING COMPLETE',flush=True)
if __name__=='__main__':main()
