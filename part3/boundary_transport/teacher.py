"""GT-guided repairability diagnostic and train-only pseudo-displacement targets."""
import argparse,json,time
import numpy as np,h5py,cv2,torch
from scipy.ndimage import distance_transform_edt
from core import *
from metrics import mask,canny
from scoring import FrameMetrics
from prepare import DATA

def edge_distance(g,m):
    e=canny(g,m)
    return (distance_transform_edt(~e).clip(0,8)/8).astype(np.float32)

def optimize(base,normal,full,g,m,distance,iterations=60):
    state=torch.zeros((len(base),1,base.shape[-2]//CELL,base.shape[-1]//CELL),device=base.device,requires_grad=True)
    opt=torch.optim.Adam([state],lr=.08);identity=identity_sample(base)
    with torch.no_grad():p,disp=render(base,normal,full,state,identity);best=warp_loss(p,disp,base,g,m,full,distance,state).item();chosen=state.detach().clone()
    for k in range(iterations):
        p,disp=render(base,normal,full,state,identity);loss=warp_loss(p,disp,base,g,m,full,distance,state);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            state.clamp_(-1,1);p,disp=render(base,normal,full,state,identity);value=warp_loss(p,disp,base,g,m,full,distance,state).item()
            if value<best:best=value;chosen=state.detach().clone()
    return chosen,best

def load(f,i):
    with np.load(WORK/'cache'/f'{i:04d}.npz') as z:base=z['base'];normal=z['normal'].astype(np.float32);full=z['gate_full'].astype(np.float32);sam=z['gate_sam'].astype(np.float32)
    g=f['depths'][i].T.copy();m=mask(g);dist=edge_distance(g,m)
    vals=[base[None],normal,full[None],g[None],m[None].astype(np.float32),dist[None]]
    return [torch.from_numpy(v[None]).cuda() for v in vals],sam,g,m

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['pilot','train']);args=parser.parse_args();torch.set_num_threads(4);cv2.setNumThreads(1)
    split=json.loads((WORK/'split.json').read_text());folder=WORK/'teachers';folder.mkdir(exist_ok=True)
    config={'representation':'quarter-resolution scalar normal-displacement lattice; full-resolution gates/normals/rendering','max_displacement_pixels':MAX_PIXELS,'source_band_pixels':BAND_PIXELS,'SAM_proximity_pixels':4,'teacher':'60 projected Adam steps lr.08, best training objective including identity; GT target only for train labels and explicitly marked dev diagnostic','loss':{'ROI_relative':.5,'signed_log_gradient':2.,'soft_predicted_edge_GT_distance':.1,'lattice_TV':.003,'lattice_magnitude':.001,'Jacobian_fold_penalty':.01},'test_GT_teacher':False,'references':['https://arxiv.org/abs/2002.12730','https://arxiv.org/abs/2210.02747']}
    (WORK/'geometry_config.json').write_text(json.dumps(config,indent=2))
    if args.stage=='pilot':
        ids=split['train_ids'][:8]+np.array(split['val_ids'])[np.linspace(0,len(split['val_ids'])-1,16,dtype=int)].tolist()
    else:ids=split['train_ids']
    rows=[];started=time.perf_counter()
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for n,i in enumerate(ids):
            path=folder/f'{i:04d}.npz'
            if args.stage=='train' and path.exists():continue
            if not (WORK/'cache'/f'{i:04d}.npz').exists():raise FileNotFoundError('Run part3/run.py prepare first')
            vals,sam,g,m=load(f,i);base,normal,full,gg,mm,dist=vals;state,best=optimize(base,normal,full,gg,mm,dist)
            if i in split['train_ids']:np.savez_compressed(path,state=state[0,0].cpu().numpy().astype(np.float16),objective=best)
            if args.stage=='pilot':
                scorer=FrameMetrics(g);row={'id':int(i),'split':'train' if i in split['train_ids'] else 'development','base':scorer.score(base[0,0].cpu().numpy()),'objective':best}
                for part,gate in [('full',full),('sam',torch.from_numpy(sam[None,None]).cuda())]:
                    with torch.no_grad():p,disp=render(base,normal,gate,state);row[part]=scorer.score(p[0,0].cpu().numpy())
                rows.append(row);print('PILOT',i,row['base']['canny_edge_f1'],row['sam']['canny_edge_f1'],flush=True)
            if n%50==0:print(args.stage,n+1,len(ids),'seconds',time.perf_counter()-started,flush=True)
    if args.stage=='pilot':
        result={'rows':rows,'scope':'GT-guided capacity diagnostic, NOT deployable results and NOT a guaranteed global optimum','test_GT_used':False}
        for subset in ['train','development']:
            rr=[r for r in rows if r['split']==subset];result[subset]={part:{k:float(np.mean([r[part][k] for r in rr])) for k in rr[0][part]} for part in ['base','full','sam']}
        (WORK/'repairability.json').write_text(json.dumps(result,indent=2))
    else:(WORK/'TEACHERS_COMPLETE.json').write_text(json.dumps({'train_images':639,'test_GT_used':False}))
    print('TEACHER STAGE COMPLETE',args.stage,flush=True)
if __name__=='__main__':main()
