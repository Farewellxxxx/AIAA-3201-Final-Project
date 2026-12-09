"""Official distilled-GPU model evaluation; no SAM dependency by default."""
import argparse,csv,json,hashlib
import numpy as np,h5py,torch
from efficient_model import *
from diagnostics import BoundaryMetrics
from course_protocol import nyu_metrics

def mean(rows):return {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='id'}

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',default=['raw','base','four_13'],help='raw/calibrated/base/single_base/original_sam/four_13_cpu/four_13_unadapted or four_SEED/single_SEED')
    p.add_argument('--output',type=Path);p.add_argument('--limit',type=int,default=0);p.add_argument('--ids-file',type=Path);p.add_argument('--save-predictions',action='store_true')
    p.add_argument('--save-full-models',nargs='+',default=[],help='Save all predictions only for these models')
    p.add_argument('--save-case-ids',nargs='+',type=int,default=[],help='Save predictions for these image IDs across all evaluated models')
    args=p.parse_args();setup()
    save_full=set(args.save_full_models);save_cases=set(args.save_case_ids)
    ids=json.loads((OLD/'split.json').read_text())['test_ids'];official_ids=list(ids)
    if args.ids_file:
        ids=json.loads(args.ids_file.read_text())
        if not isinstance(ids,list) or not ids or any(type(i)is not int for i in ids) or len(set(ids))!=len(ids) or not set(ids).issubset(official_ids):raise ValueError('IDs must be distinct integers in the official test split')
    if args.limit:ids=ids[:args.limit]
    if not ids:raise ValueError('No test images selected')
    selection=WORK/'evaluation/selection_frozen.json';digest=hashlib.sha256(selection.read_bytes()).hexdigest();choices=json.loads(selection.read_text())['methods']
    learned=[n for n in args.models if n not in ['raw','calibrated','base','single_base','original_sam','four_13_unadapted']]
    for name in learned:
        if name.removesuffix('_cpu') not in choices:raise ValueError(f'Unknown model {name}')
    pipelines={}
    for name in learned:
        clean=name.removesuffix('_cpu');kind,seed=clean.rsplit('_',1);pipelines[name]=Pipeline(kind,int(seed)).cuda().eval()
    anchor=next((m for m in pipelines.values() if m.kind=='four'),None)
    if anchor is None and any(k in args.models for k in ('base','four_13_unadapted')):anchor=Pipeline('four').cuda().eval()
    single_anchor=next((m for m in pipelines.values() if m.kind=='single'),None)
    if single_anchor is None and 'single_base' in args.models:single_anchor=Pipeline('single').cuda().eval()
    unadapted_head=None
    if 'four_13_unadapted' in args.models:
        unadapted_head=old.Transport().cuda().eval()
        unadapted_head.load_state_dict(torch.load(OLD/'models/fm_13.pt',map_location='cpu',weights_only=True)['state_dict'])
    legacy=None
    if 'original_sam'in args.models:
        from predict import Pipeline as Original
        legacy=Original('fm_13')
    out=args.output or WORK/'evaluation/reproduced';out.mkdir(parents=True,exist_ok=True);rows={n:[] for n in args.models};error=0.
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for j,i in enumerate(ids):
            rgb=f['images'][i].transpose(2,1,0).copy();gt=f['depths'][i].T.copy();raw=raw_depth(i)
            color=torch.from_numpy(rgb.transpose(2,0,1)[None].astype(np.float32)/255).cuda();u=torch.from_numpy(raw[None,None]).cuda()
            base4=anchor.base(color,u) if anchor else None
            base1=single_anchor.base(color,u) if single_anchor else None
            local={}
            for name in args.models:
                gate=displacement=None;source=None
                if name=='raw':pred=raw
                elif name=='calibrated':pred=(raw*SCALE).astype(np.float32)
                elif name=='base':pred=base4[0,0].cpu().numpy()
                elif name=='single_base':pred=base1[0,0].cpu().numpy()
                elif name=='four_13_unadapted':
                    key=('four','gpu')
                    if key not in local:
                        n,full=depth_geometry(base4);local[key]=(base4,n,full,anchor.student(color,base4))
                    b,n,full,q=local[key];pp,dd,gg,_=head_prediction(unadapted_head,color,b,n,full,q,choices['four_13']['alpha'])
                    pred=pp[0,0].cpu().numpy();source=b[0,0].cpu().numpy();gate=gg[0,0].cpu().numpy();displacement=dd[0].cpu().numpy()
                elif name=='original_sam':
                    labels=None;lp=LABELS/f'{i:04d}.npz'
                    if lp.exists():
                        with np.load(lp)as z:labels=z['sam_labels']
                    if labels is None:
                        from semantics import load_generator
                        if legacy.generator is None:legacy.generator=load_generator(None)
                    pred,info=legacy(rgb,raw,labels);source=info['base'];gate=info['gate'];displacement=info['displacement']
                else:
                    m=pipelines[name];mode='cpu'if name.endswith('_cpu')else'gpu';key=(m.kind,mode)
                    if key not in local:
                        b=base4 if m.kind=='four'and base4 is not None else (base1 if m.kind=='single' and base1 is not None else m.base(color,u))
                        if mode=='gpu':n,full=depth_geometry(b)
                        else:
                            nn,gg=cpu_geometry(b[0,0].cpu().numpy());n=torch.from_numpy(nn[None]).cuda();full=torch.from_numpy(gg[None,None]).cuda()
                        local[key]=(b,n,full,m.student(color,b))
                    b,n,full,q=local[key];pp,dd,gg,_=head_prediction(m.head,color,b,n,full,q,m.alpha)
                    pred=pp[0,0].cpu().numpy();source=b[0,0].cpu().numpy();gate=gg[0,0].cpu().numpy();displacement=dd[0].cpu().numpy()
                met=BoundaryMetrics(gt,rgb,pred if source is None else source).score(pred,gate,displacement)
                reference=nyu_metrics(pred,gt);error=max(error,max(abs(met[k]-v)for k,v in reference.items()));assert error<1e-10
                if gate is not None:assert met['protected_max_change_m']==0 and met['max_displacement_px']<=4.00002
                rows[name].append({'id':i,**met})
                if args.save_predictions or (name in save_full) or (i in save_cases):
                    folder=out/'predictions'/name;folder.mkdir(parents=True,exist_ok=True);np.save(folder/f'{i:04d}.npy',pred.astype(np.float32))
            if j%100==0:print('Official Part3 NYU test',j+1,len(ids),flush=True)
    summary={}
    for name,rr in rows.items():
        with(out/f'{name}.csv').open('w')as fp:w=csv.DictWriter(fp,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
        summary[name]=mean(rr)
    assert hashlib.sha256(selection.read_bytes()).hexdigest()==digest
    record={'official_part3_model':'four_13_gpu','count':len(ids),'complete_official_test':len(ids)==654 and set(ids)==set(official_ids),'selection_sha256':digest,'GT_used_for_inference':False,'default_online_SAM':False,'max_course_metric_difference':error,'methods':summary,'scope':'Cached raw UniDepthV2 for accuracy scoring; use benchmark for RGB-to-depth latency. original_sam explicitly requires legacy SAM assets.'}
    tmp=out/'summary.json.tmp';tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(out/'summary.json');print(json.dumps(record,indent=2))
if __name__=='__main__':main()
