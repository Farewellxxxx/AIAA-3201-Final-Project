"""Fresh-process RGB->CPU depth timing, same GPU/frames for all variants."""
import argparse,json,time,subprocess,sys
import numpy as np,h5py,torch
from efficient_model import *
METHODS=['raw','original','nosam_original','four_cpu','four_gpu','single_gpu']

def backbone():
    from unidepth_input import load_model
    return load_model()

@torch.no_grad()
def worker(name):
    setup();torch.manual_seed(1337);ids=json.loads((OLD/'split.json').read_text())['test_ids'];timed=np.array(ids)[np.linspace(2,len(ids)-1,12,dtype=int)].tolist();chosen=ids[:2]+timed
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:frames=[f['images'][i].transpose(2,1,0).copy() for i in chosen]
    raw_model=backbone();counts={'UniDepthV2':sum(p.numel() for p in raw_model.parameters())};pipe=None
    if name in ['original','nosam_original']:
        from predict import Pipeline as Original
        pipe=Original('fm_13' if name=='original' else 'nosam_fm_13',generate_sam=name=='original')
        counts.update(base=sum(p.numel() for p in pipe.base.parameters()),head=sum(p.numel() for p in pipe.transport.parameters()),student=0,SAM=sum(p.numel() for p in pipe.generator.predictor.model.parameters()) if pipe.generator else 0)
    elif name!='raw':
        pipe=Pipeline('single' if name=='single_gpu' else 'four').cuda().eval()
        counts.update(base=sum(p.numel() for p in pipe.base.parameters()),head=sum(p.numel() for p in pipe.head.parameters()),student=sum(p.numel() for p in pipe.student.parameters()),SAM=0)
    rows=[]
    for j,(i,rgb) in enumerate(zip(chosen,frames)):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        if name in ['four_cpu','four_gpu','single_gpu']:
            # Match published training RGB rounding, upload once; recover exact
            # uint8 backbone input onGPU without a second host image upload.
            color=torch.from_numpy(rgb.transpose(2,0,1)[None].astype(np.float32)/255).cuda()
            image=(color[0]*255).round().to(torch.uint8)
        else:image=torch.from_numpy(rgb).permute(2,0,1).cuda()
        raw=raw_model.infer(image)['depth'].float();torch.cuda.synchronize();after_raw=time.perf_counter()
        sam_time=0.
        if name in ['original','nosam_original']:
            raw_cpu=raw[0,0].cpu().numpy();labels=None
            if name=='original':
                from semantics import native_slic,sam_partition
                ss=time.perf_counter()
                with torch.autocast('cuda',dtype=torch.float16):masks=pipe.generator.generate(rgb)
                labels,_,_=sam_partition(masks,native_slic(rgb,raw_cpu));del masks;torch.cuda.synchronize();sam_time=time.perf_counter()-ss
            prediction,info=pipe(rgb,raw_cpu,labels);del info
        elif name=='raw':prediction=raw[0,0].cpu().numpy()
        else:
            prediction,info=pipe(color,raw,'cpu' if name=='four_cpu' else 'gpu');prediction=prediction[0,0].cpu().numpy();del info
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        assert prediction.shape==(480,640) and np.isfinite(prediction).all()
        if j>=2:rows.append({'id':i,'total_seconds':elapsed,'backbone_seconds':after_raw-start,'SAM_SLIC_seconds':sam_time,'post_seconds':elapsed-(after_raw-start),'non_SAM_post_seconds':elapsed-(after_raw-start)-sam_time,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20})
    result={'method':name,'GPU':torch.cuda.get_device_name(),'torch':str(torch.__version__),'cuda':torch.version.cuda,'input':[480,640],'parameters':counts,'total_parameters':sum(counts.values()),'rows':rows,'median':{k:float(np.median([r[k] for r in rows])) for k in rows[0] if k!='id'},'mean':{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='id'},'p90_total_seconds':float(np.percentile([r['total_seconds'] for r in rows],90)),'scope':'In-memory RGB to CPU float32 depth, weights resident, no prediction/SAM/geometry cache;12 fixed officialtest frames after2 warmups, independent process each method. Includes UniDepth and all postprocessing used, excludes model loading/disk I-O/scoring. FP16 official UniDepth/SAM, FP32 learned modules.'}
    (WORK/'evaluation'/f'benchmark_{name}.json').write_text(json.dumps(result,indent=2));print('BENCHMARK',name,result['median'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',choices=METHODS);p.add_argument('--methods',nargs='+',choices=METHODS,default=['raw','four_gpu']);args=p.parse_args();(WORK/'evaluation').mkdir(exist_ok=True)
    if args.worker:worker(args.worker);return
    summary={}
    for name in args.methods:
        subprocess.run([sys.executable,str(CODE/'benchmark_efficient.py'),'--worker',name],check=True)
        summary[name]=json.loads((WORK/'evaluation'/f'benchmark_{name}.json').read_text())
    (WORK/'evaluation/benchmark.json').write_text(json.dumps(summary,indent=2));print('BENCHMARK COMPLETE',flush=True)
if __name__=='__main__':main()
