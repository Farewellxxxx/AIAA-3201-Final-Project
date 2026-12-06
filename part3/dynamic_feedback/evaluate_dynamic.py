"""Dev-only settings; identical NYU metrics, frozen choices before test."""
import argparse,json,csv,hashlib,time,subprocess,sys
import numpy as np,h5py,torch,cv2
from model import *
from data_dynamic import DATA,cache_row,vectors_for
from train_dynamic import JOBS
from train import cost
from scoring import FrameMetrics
from diagnostics import BoundaryMetrics
from course_protocol import nyu_metrics

def mean(rows):return {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='id'}
def writecsv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def inputs(f,i):
    z=cache_row(i);rgb=f['images'][i].transpose(2,1,0).copy();v=vectors_for(i,rgb,z['sam_edge'])
    zeros=np.zeros_like(z['base'],np.float32);small=np.zeros((120,160),np.float32)
    arrays=[rgb.transpose(2,0,1).astype(np.float32)/255,z['base'][None],zeros[None],zeros[None],z['normal'],z['gate_sam'][None],z['sam_edge'][None],z['offset'][None],small[None],zeros[None],v]
    return [torch.from_numpy(a[None].astype(np.float32)).cuda() for a in arrays],z,rgb
def load(name):
    role,seed=name.rsplit('_',1);ck=torch.load(WORK/'models'/f'{name}.pt',map_location='cpu',weights_only=True)
    m=Feedback().cuda().eval();m.load_state_dict(ck['state_dict']);return m,ck
def names():return [f'{r}_{s}' for r,s in JOBS]+['dynamic_bridge_13_frozen']
def model_name(name):return name.removesuffix('_frozen')
def dynamic(name):return not (name.startswith('static_') or name.endswith('_frozen'))
def eligible(r,b):return r['absrel']<=b['absrel']*1.005 and r['rmse']<=b['rmse']*1.005 and r['delta1']>=b['delta1']-.001

@torch.no_grad()
def dev():
    assert (WORK/'TRAINING_COMPLETE.json').exists();out=WORK/'evaluation';out.mkdir(exist_ok=True)
    ids=json.loads((OLD/'split.json').read_text())['val_ids'];selection={'methods':{},'test_GT_read':False};scorers={};bases=[]
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for i in ids:
            s=FrameMetrics(f['depths'][i].T.copy());scorers[i]=s
            with np.load(OLD/'cache'/f'{i:04d}.npz') as z:bases.append(s.score(z['base']))
        baseline=mean(bases);selection['base']=baseline
        for name in names():
            path=out/f'dev_{name}.json'
            if path.exists():selection['methods'][name]=json.loads(path.read_text());continue
            model,ck=load(model_name(name));rows={n:{a:[] for a in [0.,.25,.5,1.]} for n in [1,2,4]};start=time.perf_counter()
            for j,i in enumerate(ids):
                b,z,rgb=inputs(f,i);ctx=context(b)
                for n in rows:
                    state=integrate(model,b,n,dynamic(name),ctx)
                    for a in rows[n]:
                        if a==0:r=bases[j]
                        else:
                            p,_=old.render(b[1],b[4],b[5],state*a);r=scorers[i].score(p[0,0].cpu().numpy())
                        rows[n][a].append(r)
            stats={str(n):{str(a):mean(rr) for a,rr in aa.items()} for n,aa in rows.items()};candidates=[];by_n={}
            for n,aa in rows.items():
                allowed=[(cost(stats[str(n)][str(a)]),a) for a in aa if eligible(stats[str(n)][str(a)],baseline)]
                _,by_n[str(n)]=min(allowed)
                candidates.extend((v,n,a) for v,a in allowed)
            _,n,a=min(candidates);record={'steps':n,'alpha':a,'alpha_by_nfe':by_n,'all_strengths':stats,'checkpoint_step':ck['step'],'seconds':time.perf_counter()-start}
            path.write_text(json.dumps(record,indent=2));selection['methods'][name]=record;print('SELECT',name,n,a,stats[str(n)][str(a)],flush=True)
    (out/'selection_frozen.json').write_text(json.dumps(selection,indent=2));print('DEVELOPMENT COMPLETE',flush=True)

@torch.no_grad()
def test(part=0,parts=1):
    out=WORK/'evaluation';sp=out/'selection_frozen.json';digest=hashlib.sha256(sp.read_bytes()).hexdigest();sel=json.loads(sp.read_text());summary={};checks={}
    ids=json.loads((OLD/'split.json').read_text())['test_ids'];cases=out/'cases';cases.mkdir(exist_ok=True)
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for name in names()[part::parts]:
            path=out/f'test_{name}.csv'
            if path.exists():
                rows=list(csv.DictReader(path.open()));rows=[{k:float(v) for k,v in r.items()} for r in rows];summary[name]=mean(rows);continue
            model,ck=load(model_name(name));rec=sel['methods'][name]
            # Primary seed reports NFE1/2/4; replicas report independently selected NFE.
            ns=[1,2,4] if model_name(name).endswith('_13') else [rec['steps']]
            allrows={n:[] for n in ns};rawrows={n:[] for n in ns};times={n:[] for n in ns};error=0.
            for j,i in enumerate(ids):
                b,z,rgb=inputs(f,i);g=f['depths'][i].T.copy();scorer=BoundaryMetrics(g,rgb,z['base']);ctx=context(b)
                for n in ns:
                    torch.cuda.synchronize();start=time.perf_counter()
                    state=integrate(model,b,n,dynamic(name),ctx);a=rec['alpha_by_nfe'][str(n)]
                    pred,disp=old.render(b[1],b[4],b[5],state*a);torch.cuda.synchronize();times[n].append(time.perf_counter()-start)
                    p=pred[0,0].cpu().numpy();d=disp[0].cpu().numpy();r=scorer.score(p,z['gate_sam'],d)
                    if a==1.:rawmetric=r
                    else:
                        raw,rawdisp=old.render(b[1],b[4],b[5],state)
                        rawmetric=scorer.score(raw[0,0].cpu().numpy(),z['gate_sam'],rawdisp[0].cpu().numpy())
                    rawrows[n].append({'id':i,**rawmetric})
                    assert r['protected_max_change_m']==0
                    assert r['max_displacement_px']<=4.00002
                    ref=nyu_metrics(p,g);error=max(error,max(abs(ref[k]-r[k]) for k in ref));assert error<1e-10
                    allrows[n].append({'id':i,**r})
                    if name in ['dynamic_bridge_13','static_bridge_13','dynamic_rollout_13','dynamic_linear_13'] and i in [0,87,468,516]:
                        np.savez_compressed(cases/f'{name}_n{n}_{i:04d}.npz',prediction=p,displacement=d,state=state[0,0].cpu().numpy())
                if j%200==0:print('TEST',name,j,flush=True)
            for n,rr in allrows.items():
                writecsv(out/f'test_{name}_n{n}.csv',rr)
                writecsv(out/f'raw_{name}_n{n}.csv',rawrows[n])
                summary[f'{name}_n{n}']={**mean(rr),'seconds_under_parallel_evaluation':float(np.median(times[n][10:])),'steps':n,'alpha':rec['alpha_by_nfe'][str(n)]}
                summary[f'raw_{name}_n{n}']={**mean(rawrows[n]),'steps':n,'alpha':1.}
            writecsv(path,allrows[rec['steps']]);summary[name]=summary[f'{name}_n{rec["steps"]}'];checks[name]={'images':len(ids),'max_course_metric_difference':error}
            print('RESULT',name,summary[name],flush=True)
    assert hashlib.sha256(sp.read_bytes()).hexdigest()==digest
    previous=json.loads((OLD/'evaluation/test_summary.json').read_text())
    for key in ['base','fm_13','continued_13','rollout_13','previous_unidepth','previous_reg_13']:summary['previous_'+key]=previous[key]
    (out/f'test_summary_part{part}.json').write_text(json.dumps(summary,indent=2));(out/f'checks_part{part}.json').write_text(json.dumps(checks,indent=2));print('TEST PART COMPLETE',part,flush=True)

def parallel_test(parts):
    out=WORK/'evaluation';sp=out/'selection_frozen.json';digest=hashlib.sha256(sp.read_bytes()).hexdigest()
    workers=[subprocess.Popen([sys.executable,str(CODE/'evaluate_dynamic.py'),'test','--part',str(j),'--parts',str(parts)]) for j in range(parts)]
    codes=[p.wait() for p in workers];assert all(c==0 for c in codes),codes
    summary={};checks={}
    for j in range(parts):
        summary.update(json.loads((out/f'test_summary_part{j}.json').read_text()));checks.update(json.loads((out/f'checks_part{j}.json').read_text()))
    assert all(name in summary for name in names())
    assert hashlib.sha256(sp.read_bytes()).hexdigest()==digest
    (out/'test_summary.json').write_text(json.dumps(summary,indent=2));(out/'checks.json').write_text(json.dumps(checks,indent=2));(out/'TEST_COMPLETE.json').write_text(json.dumps({'n':654,'selection_sha256':digest,'settings_unchanged':True,'independent_model_workers':parts}));print('TEST COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['dev','test']);p.add_argument('--part',type=int);p.add_argument('--parts',type=int,default=3);args=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    if args.stage=='dev':dev()
    elif args.part is not None:test(args.part,args.parts)
    else:parallel_test(args.parts)
