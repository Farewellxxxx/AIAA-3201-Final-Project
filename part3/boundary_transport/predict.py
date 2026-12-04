"""GT-free geometric refinement; optional uncached SAM generation."""
import argparse,json,sys,time
import numpy as np,torch,cv2
from PIL import Image
from core import *
from geometry import geometry,semantic_offset
from prepare import frozen,context
from train import specification
from semantics import native_slic,sam_partition
from locations import SAM_SOURCE,SAM_WEIGHT

class Pipeline:
    def __init__(self,name,generate_sam=False):
        self.name=name;role=name.rsplit('_',1)[0];self.spec=specification(role);selection=json.loads((WORK/'evaluation/selection_frozen.json').read_text());self.choice=selection['methods'][name];self.n=self.choice['steps'];self.alpha=self.choice['alpha'];self.scale=json.loads((WORK/'scale_fit.json').read_text())['scale']
        self.transport=Transport().cuda().eval();self.transport.load_state_dict(torch.load(WORK/'models'/f'{name}.pt',map_location='cpu',weights_only=True)['state_dict'])
        self.base=frozen.Refiner().cuda().eval();self.base.load_state_dict(torch.load(WORK/'references/base_recurrent_13.pt',map_location='cpu',weights_only=True)['state_dict']);self.generator=None
        if generate_sam and self.spec['sam']:
            sys.path.insert(0,str(SAM_SOURCE));from segment_anything import sam_model_registry,SamAutomaticMaskGenerator
            model=sam_model_registry['vit_b'](checkpoint=str(SAM_WEIGHT)).cuda().eval();self.generator=SamAutomaticMaskGenerator(model,points_per_side=16,points_per_batch=64,pred_iou_thresh=.88,stability_score_thresh=.92,crop_n_layers=0,box_nms_thresh=.7,min_mask_region_area=0)
    @torch.no_grad()
    def make_base(self,rgb,raw,source='recurrent'):
        coarse=(raw*self.scale).astype(np.float32);r=torch.from_numpy(rgb.transpose(2,0,1)[None].astype(np.float32)/255).cuda()
        if source=='recurrent':
            u=torch.from_numpy(coarse[None,None]).cuda();cx=torch.from_numpy(context(rgb,coarse)[None]).cuda();base=frozen.predict(self.base,r,u,cx,'recurrent',4)[0,0].cpu().numpy()
        else:base=raw if source=='raw' else coarse
        return base,r
    @torch.no_grad()
    def __call__(self,rgb,raw,labels=None,source='recurrent'):
        base,r=self.make_base(rgb,raw,source)
        if labels is None:
            if not self.spec['sam']:labels=np.zeros(base.shape,np.uint16)
            else:
                assert self.generator is not None,'Provide cached SAM labels or enable SAM generation'
                with torch.autocast('cuda',dtype=torch.float16):masks=self.generator.generate(rgb)
                labels,_,_=sam_partition(masks,native_slic(rgb,raw))
        normal,full,sam,edge=geometry(base,labels);gate=sam if self.spec['sam'] else full
        # Match the stored FP16 geometry features used in all benchmark inference.
        normal=normal.astype(np.float16).astype(np.float32);gate=gate.astype(np.float16).astype(np.float32)
        offset=semantic_offset(base,normal,edge).astype(np.float16).astype(np.float32)
        vals=[base[None],normal,gate[None],edge[None],offset[None]];b,n,g,e,o=[torch.from_numpy(v[None].astype(np.float32)).cuda() for v in vals];c=condition(r,b,n,g,e,o,self.spec['sam']);state=infer(self.transport,c,self.spec['kind'],self.n);prediction,displacement=render(b,n,g,state*self.alpha)
        return prediction[0,0].cpu().numpy(),{'base':base,'gate':gate,'displacement':displacement[0].cpu().numpy(),'labels':labels}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--rgb',required=True);parser.add_argument('--depth',help='optional raw metric UniDepth .npy; otherwise run official RGB-only UniDepthV2');parser.add_argument('--labels',help='optional SAM .npz with sam_labels');parser.add_argument('--model',default='fm_13');parser.add_argument('--source',choices=['recurrent','raw','calibrated'],default='recurrent');parser.add_argument('--output',required=True);args=parser.parse_args();torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    rgb=np.asarray(Image.open(args.rgb).convert('RGB'))
    if rgb.shape[:2]!=(480,640):raise ValueError('This course checkpoint expects RGB480x640; resize explicitly before inference')
    if args.depth:raw=np.load(args.depth).astype(np.float32)
    else:
        from unidepth_input import load_model,predict
        backbone=load_model();raw=predict(backbone,rgb);del backbone
    assert rgb.shape[:2]==raw.shape and raw.shape==(480,640);assert np.isfinite(raw).all() and (raw>0).all()
    labels=None
    if args.labels:
        with np.load(args.labels) as z:labels=z['sam_labels']
    pipe=Pipeline(args.model,generate_sam=labels is None);p,_=pipe(rgb,raw,labels,args.source);Path(args.output).parent.mkdir(parents=True,exist_ok=True);np.save(args.output,p);print(json.dumps({'model':args.model,'source':args.source,'NFE':pipe.n,'alpha':pipe.alpha,'GT_used':False,'output':args.output}))
if __name__=='__main__':main()
