import argparse,json,time,gc,hashlib
import numpy as np,torch
from efficient_model import *
from data_efficient import Development
from scoring import FrameMetrics

def cost(m):return -m['canny_edge_f1']-.25*m['hard_edge_f1']+.5*m['boundary_absrel']+.1*m['absrel']

def distillation(student,b):
    q=student(b[0],b[1]);target=b[6];w=F.avg_pool2d(b[5],4,4);den=w.sum().clamp_min(1)
    edge=F.binary_cross_entropy(q[:,:1].clamp(1e-5,1-1e-5),target[:,:1],reduction='none')
    edge=(edge*(1+4*target[:,:1])).mean()
    support=(F.binary_cross_entropy(q[:,1:2].clamp(1e-5,1-1e-5),target[:,1:2],reduction='none')*w).sum()/den
    offset=(F.smooth_l1_loss(q[:,2:3],target[:,2:3],reduction='none',beta=.1)*w).sum()/den
    return edge+support+4*offset

@torch.no_grad()
def student_score(model,data):
    model.eval();v=[float(distillation(model,data.batch(ids=[i],crop=False))) for i in data.panel_ids];model.train();return float(np.mean(v))

def fit_student(data,updates):
    path=WORK/'models/student.pt'
    if (WORK/'logs/student.json').exists():return
    torch.manual_seed(13);data.rng=np.random.default_rng(13);model=Student().cuda();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);best=student_score(model,data);trace=[];start=time.perf_counter()
    def save(step,value,last=False):torch.save({'state_dict':model.state_dict(),'step':step,'dev_distillation':value,'GT_used_for_distillation':False},WORK/'models'/('student_last.pt' if last else 'student.pt'))
    save(0,best)
    for k in range(1,updates+1):
        b=data.batch(batch=16);v=distillation(model,b);assert torch.isfinite(v);opt.zero_grad();v.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if k%500==0 or k==updates:
            val=student_score(model,data);trace.append({'step':k,'train_loss':float(v.detach()),'dev_loss':val,'seconds':time.perf_counter()-start});print('STUDENT',trace[-1],flush=True)
            if val<best:best=val;save(k,val)
    save(updates,val,True);(WORK/'logs/student.json').write_text(json.dumps(trace,indent=2))

def fm_loss(head,student,b):
    with torch.no_grad():q=student(b[0],b[1])
    c,gate=distilled_condition(b[0],b[1],b[4],b[5],q);target=b[7];active=F.avg_pool2d(b[3]*gate,4,4);den=active.sum().clamp_min(1)
    t=torch.rand(len(target),device=target.device);t=torch.where(torch.rand_like(t)<.2,torch.zeros_like(t),t)
    v=head(c,t[:,None,None,None]*target,t);matching=((v-target).square()*active).sum()/den
    state=head(c,torch.zeros_like(target),0.);p,d=old.render(b[1],b[4],gate,state)
    return matching+old.warp_loss(p,d,b[1],b[2],b[3],gate,b[8],state)

@torch.no_grad()
def head_score(head,student,data):
    head.eval();rows=[]
    for i in data.panel_ids:
        b=data.batch(ids=[i],crop=False);q=student(b[0],b[1]);p,*_=head_prediction(head,b[0],b[1],b[4],b[5],q)
        rows.append(FrameMetrics(b[2][0,0].cpu().numpy()).score(p[0,0].cpu().numpy()))
    result={k:float(np.mean([r[k] for r in rows])) for k in rows[0]};head.train();return cost(result),result

def fit_head(student,data,seed,updates):
    name=f'{data.kind}_{seed}'
    if (WORK/'logs'/f'{name}.json').exists():return
    torch.manual_seed(seed);data.rng=np.random.default_rng(seed);head=old.Transport().cuda();checkpoint=OLD/'models'/f'fm_{seed}.pt';head.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict'])
    initial=hashlib.sha256(checkpoint.read_bytes()).hexdigest();opt=torch.optim.AdamW(head.parameters(),lr=1e-5,weight_decay=1e-4);best,met=head_score(head,student,data);trace=[];start=time.perf_counter()
    def save(step,val,metrics,last=False):torch.save({'state_dict':head.state_dict(),'step':step,'dev_cost':val,'metrics':metrics,'kind':data.kind,'seed':seed,'initial_checkpoint_sha256':initial},WORK/'models'/f'{name}{"_last" if last else ""}.pt')
    save(0,best,met)
    for k in range(1,updates+1):
        b=data.batch();v=fm_loss(head,student,b);assert torch.isfinite(v);opt.zero_grad();v.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step()
        if k%250==0 or k==updates:
            val,met=head_score(head,student,data);trace.append({'step':k,'loss':float(v.detach()),'cost':val,'metrics':met,'seconds':time.perf_counter()-start});print('HEAD',name,trace[-1],flush=True)
            if val<best:best=val;save(k,val,met)
    save(updates,val,met,True);(WORK/'logs'/f'{name}.json').write_text(json.dumps(trace,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--student-updates',type=int,default=3000);p.add_argument('--head-updates',type=int,default=1500);p.add_argument('--kinds',nargs='+',choices=['four','single'],default=['four']);args=p.parse_args();setup()
    for d in ['models','logs']:(WORK/d).mkdir(exist_ok=True)
    config={'baseline':'original fm_13, frozen recurrent4, onlineSAM+SLIC+CPUgeometry','variants':['distilledSAM +CPUdepthgeometry','distilledSAM +GPUdepthgeometry','distilledSAM +single-step direct-depth regressor +GPUgeometry'],'student_parameters':sum(p.numel() for p in Student().parameters()),'student_teacher':'cached GT-free SAM boundary, gate/full-band support and nearest-SAM normal offset; train639 only','student_updates':args.student_updates,'student_lr':3e-4,'student_seed':13,'student_frozen_and_shared':True,'head_updates':args.head_updates,'head_lr':1e-5,'head_seeds':[13,37,73],'head_initialization':'same original fm seed for both four/single branches','head_final_NFE':1,'single_base':'existing selected reg_13, one pass, fixed weights; no new base training','single_teacher':'same60step projectedGTwarp optimization, train639 only','GPU_geometry':'exact row-nearest then17-row boundedEuclidean search inside8px, lowx/lowy tie preference; outside-band normals zero in bothCPU/GPU','GPU_context':'mean/std/quantiles and all refinement tensors remain onGPU; output transferred once','selection':'24fixeddev checkpoint panel,156dev alpha0/.25/.5/1, same boundary cost and depth guards','evaluation':'654test, original global protocol, scene bootstrap; prior test repeatedly inspected, exploratory','performance':'same localGPU, RGB-to-depth, includes UniDepth/SAM/geometry as used; no cached mask during primary benchmark'}
    config['training_kinds']=args.kinds
    if not args.smoke:(WORK/'config.json').write_text(json.dumps(config,indent=2))
    data=Development('four',args.smoke)
    if args.smoke:
        b=data.batch(batch=2);student=Student().cuda();v=distillation(student,b);v.backward();print('STUDENT SMOKE',float(v.detach()),flush=True)
        head=old.Transport().cuda();v=fm_loss(head,student,b);v.backward();assert torch.isfinite(v);print('HEAD SMOKE',float(v.detach()),flush=True);return
    fit_student(data,args.student_updates);student=Student().cuda().eval();student.load_state_dict(torch.load(WORK/'models/student.pt',map_location='cpu',weights_only=True)['state_dict'])
    if 'four' in args.kinds:
        for seed in [13,37,73]:fit_head(student,data,seed,args.head_updates)
    if 'single' in args.kinds:
        del data;gc.collect();data=Development('single')
        for seed in [13,37,73]:fit_head(student,data,seed,args.head_updates)
    (WORK/'TRAINING_COMPLETE.json').write_text(json.dumps({'sources':args.kinds,'head_seeds':[13,37,73],'test_GT_read':False}));print('TRAINING COMPLETE',flush=True)
if __name__=='__main__':main()
