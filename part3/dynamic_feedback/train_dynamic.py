import argparse,json,time,hashlib
import numpy as np,torch,cv2
from model import *
from data_dynamic import Development
from scoring import FrameMetrics
from train import cost
ROLES=['static_bridge','dynamic_linear','dynamic_bridge','dynamic_rollout']
JOBS=[(r,s) for s in [13,37,73] for r in ROLES]

@torch.no_grad()
def score(model,data,role):
    model.eval();rows=[]
    for i in data.panel_ids:
        b=data.batch(ids=[i],random_crop=False);a=integrate(model,b,4,role!='static_bridge')
        p,_=old.render(b[1],b[4],b[5],a)
        rows.append(FrameMetrics(b[2][0,0].cpu().numpy()).score(p[0,0].cpu().numpy()))
    model.train();means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return cost(means),means

def fit(data,role,seed,updates):
    name=f'{role}_{seed}';log=WORK/'logs'/f'{name}.json'
    if log.exists():return
    torch.manual_seed(seed);data.rng=np.random.default_rng(seed)
    model=Feedback().cuda();model.warmstart(seed)
    initial=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
    best,met=score(model,data,role);trace=[]
    def save(step,val,metrics,last=False):
        torch.save({'state_dict':model.state_dict(),'step':step,'panel_cost':val,'panel_metrics':metrics,'role':role,'seed':seed,'initial_sha256':initial},WORK/'models'/f'{name}{"_last" if last else ""}.pt')
    save(0,best,met);start=time.perf_counter()
    for step in range(1,updates+1):
        b=data.batch();n=2 if step<=updates//3 else 4
        value=loss(model,b,role,n);assert torch.isfinite(value)
        opt.zero_grad();value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if step%250==0 or step==updates:
            val,met=score(model,data,role);row={'step':step,'loss':float(value.detach()),'cost':val,'metrics':met,'seconds':time.perf_counter()-start};trace.append(row);print(name,row,flush=True)
            if val<best:best=val;save(step,val,met)
    save(updates,val,met,True);log.write_text(json.dumps({'initial_sha256':initial,'trace':trace},indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--updates',type=int,default=1500);args=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    for d in ['models','logs']:(WORK/d).mkdir(exist_ok=True)
    cfg={'jobs':JOBS,'updates':args.updates,'lr':1e-5,'batch':8,'source':'same selected prior reg for all four roles per seed','dynamic_channels':['current log depth','current log dx','current log dy','current edge energy','current nx','current ny','remaining SAM offset','SAM agreement','remaining RGB offset','RGB agreement'],'renderer':'fixed source, gate, normal, max4px; dynamic geometry conditions velocity only','bridge':'a_t=t*teacher+.15*sin(pi*t)*correlated Gaussian; v=teacher+.15*pi*cos(pi*t)*noise;20% extra source matching','static_bridge':'same extra features computed from original base and frozen for all steps','linear':'a_t=t*teacher,v=teacher','rollout':'actual trajectory depth loss only, no FM matching','steps':[1,2,4],'selection':'24 fixed dev checkpoint panel; full156dev steps and alpha0,.25,.5,1; same previous cost/accuracy guards','test':'654 images, no test parameter tuning; historically inspected NYU split, exploratory','original_outputs':'read only'}
    if not args.smoke:(WORK/'config.json').write_text(json.dumps(cfg,indent=2))
    data=Development(args.smoke)
    if args.smoke:
        for role in ROLES:
            model=Feedback().cuda();model.warmstart();b=data.batch(batch=2);v=loss(model,b,role,2);v.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters());print('SMOKE',role,float(v.detach()),flush=True)
        return
    for role,seed in JOBS:fit(data,role,seed,args.updates)
    (WORK/'TRAINING_COMPLETE.json').write_text(json.dumps({'jobs':JOBS,'test_GT_read':False}));print('TRAINING COMPLETE',flush=True)
if __name__=='__main__':main()
