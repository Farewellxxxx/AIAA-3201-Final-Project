"""GT-free inference; student variants require no SAM model or region labels."""
import argparse,json
from PIL import Image
from efficient_model import *

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--rgb',required=True);p.add_argument('--raw','--depth',dest='raw',help='optional raw UniDepthV2 .npy');p.add_argument('--kind',choices=['four','single'],default='four',help='four is official; single is an experimental speed control');p.add_argument('--seed',type=int,choices=[13,37,73],default=13);p.add_argument('--geometry',choices=['gpu','cpu'],default='gpu');p.add_argument('--output',required=True);args=p.parse_args();setup()
    rgb=np.asarray(Image.open(args.rgb).convert('RGB'));assert rgb.shape==(480,640,3)
    color=torch.from_numpy(rgb.transpose(2,0,1)[None].astype(np.float32)/255).cuda()
    if args.raw:
        d=np.load(args.raw)
        if d.shape!=(480,640) or not np.isfinite(d).all() or (d<=0).any():raise ValueError('Expected finite positive raw UniDepthV2 depth480x640 in meters')
        raw=torch.from_numpy(d[None,None].astype(np.float32)).cuda()
    else:
        from benchmark_efficient import backbone
        model=backbone();image=(color[0]*255).round().to(torch.uint8);raw=model.infer(image)['depth'].float();del model
    pipe=Pipeline(args.kind,args.seed).cuda().eval();pred,info=pipe(color,raw,args.geometry)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);np.save(out,pred[0,0].cpu().numpy())
    print(json.dumps({'model':args.kind+'_'+str(args.seed),'official_model':args.kind=='four' and args.geometry=='gpu' and args.seed==13,'base_steps':4 if args.kind=='four' else 1,'FM_NFE':1,'kind':args.kind,'geometry':args.geometry,'online_SAM':False,'GT_used':False,'alpha':pipe.alpha,'output':str(out)}))
if __name__=='__main__':main()
