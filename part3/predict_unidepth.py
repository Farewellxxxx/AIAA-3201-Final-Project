"""Generate this Part3 run's raw NYU cache using Python3.10+ and official infer."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'boundary_transport'))
import numpy as np,h5py,torch,cv2
from locations import DATA,RAW
from unidepth_input import load_model,predict

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['all','train','test'],default='all');p.add_argument('--limit',type=int,default=0);args=p.parse_args()
    from scipy.io import loadmat
    sp=loadmat(DATA/'splits.mat');train=(sp['trainNdxs'].ravel()-1).astype(int);test=(sp['testNdxs'].ravel()-1).astype(int)
    ids=np.r_[train,test] if args.split=='all' else train if args.split=='train' else test
    if args.limit:ids=ids[:args.limit]
    RAW.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(1337)
    model=load_model()
    with h5py.File(DATA/'nyu_depth_v2_labeled.mat') as f:
        for j,i in enumerate(ids):
            target=RAW/f'{i:04d}.npy'
            if target.exists():
                a=np.load(target,mmap_mode='r')
                if a.shape!=(480,640) or a.dtype!=np.float32 or not np.isfinite(a).all() or (a<=0).any():raise ValueError(f'Invalid existing prediction {target}')
                continue
            rgb=f['images'][i].transpose(2,1,0).copy();depth=predict(model,rgb);temp=target.with_suffix('.tmp.npy');np.save(temp,depth);temp.replace(target)
            if j%50==0:print('UniDepthV2',j+1,len(ids),flush=True)
    print('Raw UniDepthV2 cache ready:',RAW)
if __name__=='__main__':main()
