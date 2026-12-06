"""Evaluate portable Part3 inference on the fixed NYU test split."""
import argparse,csv,json,hashlib,time
from pathlib import Path
import numpy as np,h5py,torch,cv2
from core import WORK
from locations import DATA,LABELS,raw_depth
from predict import Pipeline
from course_protocol import nyu_metrics
from diagnostics import BoundaryMetrics

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',default=['raw','calibrated','base','continued_13','fm_13','rollout_13','nosam_fm_13']);p.add_argument('--source',choices=['recurrent','raw','calibrated'],default='recurrent');p.add_argument('--output');p.add_argument('--limit',type=int,default=0);p.add_argument('--save-predictions',action='store_true')
    p.add_argument('--ids-file',type=Path,help='JSON list of distinct official test IDs for a resumable evaluation shard.')
    args=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    ids=json.loads((WORK/'split.json').read_text())['test_ids'];selection=WORK/'evaluation/selection_frozen.json';digest=hashlib.sha256(selection.read_bytes()).hexdigest()
    available=json.loads(selection.read_text())['methods']
    if any(n not in available and n not in ['raw','calibrated','base'] for n in args.models):raise ValueError('Unknown method: use raw/calibrated/base or a published model name')
    if args.ids_file:
        requested=json.loads(args.ids_file.read_text())
        if not isinstance(requested,list) or not requested or any(type(i) is not int for i in requested):
            raise ValueError('Expected a nonempty JSON list of integer test IDs')
        if len(set(requested))!=len(requested) or not set(requested).issubset(ids):
            raise ValueError('IDs must be unique and belong to the official test set')
        ids=requested
    if args.limit:ids=ids[:args.limit]
    out=Path(args.output) if args.output else WORK/'evaluation/reproduced';out.mkdir(parents=True,exist_ok=True)
    learned=[n for n in args.models if n not in ['raw','calibrated','base']]
    pipes={n:Pipeline(n) for n in learned};anchor=next(iter(pipes.values()),None)
    if anchor is None and 'base' in args.models:anchor=Pipeline('fm_13')
    scale=json.loads((WORK/'scale_fit.json').read_text())['scale'];rows={n:[] for n in args.models};check=0.;generator=None
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for j,i in enumerate(ids):
            rgb=f['images'][i].transpose(2,1,0).copy();raw=raw_depth(i);gt=f['depths'][i].T.copy();labels=None
            lp=LABELS/f'{i:04d}.npz'
            if learned and lp.exists():
                with np.load(lp) as z:labels=z['sam_labels']
            if learned and labels is None and any(pipe.spec['sam'] for pipe in pipes.values()):
                from semantics import load_generator,native_slic,sam_partition
                if generator is None:generator=load_generator(None)
                with torch.autocast('cuda',dtype=torch.float16):masks=generator.generate(rgb)
                labels,_,_=sam_partition(masks,native_slic(rgb,raw));LABELS.mkdir(parents=True,exist_ok=True);np.savez_compressed(lp,sam_labels=labels)
            base=anchor.make_base(rgb,raw,args.source)[0] if anchor else raw
            scorer=BoundaryMetrics(gt,rgb,base)
            for name in args.models:
                gate=disp=None
                if name=='raw':prediction=raw
                elif name=='calibrated':prediction=(raw*scale).astype(np.float32)
                elif name=='base':prediction=base
                else:
                    prediction,info=pipes[name](rgb,raw,labels,args.source);gate=info['gate'];disp=info['displacement']
                met=scorer.score(prediction,gate,disp)
                if gate is not None:assert met['protected_max_change_m']==0.
                reference=nyu_metrics(prediction,gt);check=max(check,max(abs(met[k]-v) for k,v in reference.items()));assert check<1e-10
                rows[name].append({'id':i,**met})
                if args.save_predictions:
                    dest=out/'predictions'/name;dest.mkdir(parents=True,exist_ok=True);np.save(dest/f'{i:04d}.npy',prediction.astype(np.float32))
            if j%100==0:print('NYU test',j+1,len(ids),flush=True)
    summary={}
    for name,rr in rows.items():
        with (out/f'{name}.csv').open('w') as fp:w=csv.DictWriter(fp,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
        summary[name]={k:float(np.mean([r[k] for r in rr])) for k in rr[0] if k!='id'}
    assert hashlib.sha256(selection.read_bytes()).hexdigest()==digest
    record={'count':len(ids),'complete_official_test':len(ids)==654,'source':args.source,'backbone':'UniDepthV2 ViT-S','selection_sha256':digest,'GT_used_for_inference':False,'max_course_metric_difference':check,'methods':summary}
    # The shard collector reads this marker while other shards are still running.
    temporary = out / 'summary.json.tmp'
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(out / 'summary.json')
    print(json.dumps(record, indent=2))
if __name__=='__main__':main()
