"""Frozen-base boundary transport; matched geometric regression and FM ablations."""
import argparse,copy,json,time,hashlib
import numpy as np,torch,cv2
from core import *
from data import Development
from scoring import FrameMetrics
JOBS=[(role,s) for role in ['reg','continued','fm','rollout'] for s in SEEDS]+[('nosam_reg',13),('nosam_fm',13)]
def specification(role):
    return {'kind':'fm' if role.endswith('fm') else 'rollout' if role=='rollout' else 'reg','sam':not role.startswith('nosam')}
def cost(r):return -r['canny_edge_f1']-.25*r['hard_edge_f1']+.5*r['boundary_absrel']+.1*r['absrel']
@torch.no_grad()
def score(model,data,spec):
    model.eval();rows=[]
    for i in data.panel_ids:
        batch=data.batch(ids=[i],random_crop=False,use_sam=spec['sam']);rgb,base,g,m,normal,gate,edge,offset,target,distance=batch
        c=condition(rgb,base,normal,gate,edge,offset,spec['sam']);state=infer(model,c,spec['kind'],4);p,_=render(base,normal,gate,state)
        rows.append(FrameMetrics(g[0,0].cpu().numpy()).score(p[0,0].cpu().numpy()))
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]};assert np.isfinite(list(means.values())).all();model.train();return cost(means),means

def save(model,name,step,value,metrics,initial_sha,path=None):
    torch.save({'state_dict':model.state_dict(),'step':step,'panel_cost':value,'panel_metrics':metrics,'spec':specification(name.rsplit('_',1)[0]),'initial_sha256':initial_sha},path or WORK/'models'/f'{name}.pt')
def fit(data,role,seed,updates):
    name=f'{role}_{seed}';spec=specification(role)
    if (WORK/'logs'/f'{name}.json').exists():return
    torch.manual_seed(seed);data.rng=np.random.default_rng(seed);model=Transport().cuda()
    if role not in ['reg','nosam_reg']:
        initial='nosam_reg' if role.startswith('nosam') else 'reg';model.load_state_dict(torch.load(WORK/'models'/f'{initial}_{seed}.pt',map_location='cpu',weights_only=True)['state_dict'])
    initial_sha=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4 if role in ['reg','nosam_reg'] else 1e-5,weight_decay=1e-4)
    best,met=score(model,data,spec);save(model,name,0,best,met,initial_sha);trace=[];started=time.perf_counter()
    for step in range(1,updates+1):
        batch=data.batch(use_sam=spec['sam']);k=2 if step<=updates//3 else 4;loss=training_loss(model,batch,spec['kind'],spec['sam'],k)
        assert torch.isfinite(loss),(name,step);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if step%250==0 or step==updates:
            value,met=score(model,data,spec);row={'step':step,'rollout_steps':k,'loss':float(loss.detach()),'panel_cost':value,'metrics':met,'offset_strength':float(model.offset_strength.detach()),'seconds':time.perf_counter()-started};trace.append(row);print(name,row,flush=True)
            if value<best:best=value;save(model,name,step,value,met,initial_sha)
    save(model,name,updates,value,met,initial_sha,WORK/'models'/f'{name}_last.pt');(WORK/'logs'/f'{name}.json').write_text(json.dumps({'initial_sha256':initial_sha,'trace':trace},indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--updates',type=int,default=1500);args=p.parse_args();torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    for folder in ['models','logs']:(WORK/folder).mkdir(exist_ok=True)
    cfg={'direction':'C: edge-aware geometric refinement; no depth-value residual prediction','primary_seed':13,'replication_seeds':[37,73],'jobs':JOBS,'updates_each_stage':args.updates,'initial_reg_lr':1e-4,'adaptation_lr':1e-5,'batch':8,'crop':[192,256],'lattice_cell':CELL,'max_displacement_pixels':MAX_PIXELS,'band_pixels':BAND_PIXELS,'parameters':sum(p.numel() for p in Transport().parameters()),'frozen_base':'coarse_to_fine recurrent_13, four steps, alpha1, fixed training-only metric calibration','SAM':'cached class-agnostic objects/parts plus SLIC background, not class labels; proximity<=4px to predicted depth edges','condition':'quarter-resolution pooled RGB, base log depth/gradients, SAM edge, gate, normal, signed nearest-SAM normal offset','renderer':'full-resolution normal-displacement sampling of frozen base; exact protected-pixel identity; max4px; identity-sampling correction','source_state':'zero normal-displacement coefficients, target optimized training displacement lattice','FM_loss':'MSE(v(t*target,t),target) on active coefficients plus GT loss after actual differentiable2/4-step integration','rollout_control':'same initial reg weights and actual trajectory/render loss, removes FM path matching','FM_time':'20% t0,80% uniform; deterministic source; no random source noise or GRPO','curriculum':'first one-third adaptation updates use2-step rendering, then4; checkpoints always evaluated at4NFE','continued_reg_control':'same extra update count, same initializer, one-shot teacher regression plus render loss','budgets':'update counts match for adaptations; FM has extra interpolant evaluation; wall-clock time recorded','checkpoint_selection':'24 fixed full dev images, full strength, minimize -CannyF1-.25HardF1+.5boundaryAbsRel+.1AbsRel','final_selection':'all156dev, NFE1/2/4 and displacement strengths0/.25/.5/1; eligible AbsRel and RMSE <= frozen base*1.005, delta1 >= base-.001; same boundary-focused cost; tie lower NFE then strength','full_test_NFE':'primary13 all NFEs for FM/rollout; other seeds selected NFE; full-strength results always also reported','preservation':'original best models unchanged, SHA256 verified','scope':'NYU test set was examined in earlier experiments; new parameters selected on development only. Learned results are distinct from GT-guided repairability diagnostic.','prior_art':'Displacement-based depth refinement: Ramamonjisoa et al., CVPR2020, arXiv2002.12730. Proposed here: constrained normal-lattice FM with semantic consistency and interior identity, not first depth warping.'}
    if not args.smoke:(WORK/'config.json').write_text(json.dumps(cfg,indent=2))
    data=Development(args.smoke)
    if args.smoke:
        for kind in ['reg','fm','rollout']:
            torch.manual_seed(13);model=Transport().cuda();b=data.batch(batch=2);loss=training_loss(model,b,kind,True,2);loss.backward();assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters());print('SMOKE',kind,float(loss.detach()),flush=True)
        return
    for role,seed in JOBS:fit(data,role,seed,args.updates)
    (WORK/'TRAINING_COMPLETE.json').write_text(json.dumps({'jobs':JOBS,'test_GT_read':False}));print('TRAINING COMPLETE',flush=True)
if __name__=='__main__':main()
