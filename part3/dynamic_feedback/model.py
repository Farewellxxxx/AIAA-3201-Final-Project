"""Dynamic, GT-free feedback for bounded boundary transport.

Original modules and weights are read-only dependencies. The renderer always
samples the frozen base: feedback does not introduce repeated interpolation blur.
"""
import sys, math, os
from pathlib import Path
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent/'boundary_transport'))
import core as old
OLD=old.WORK
WORK=Path(os.environ.get('PART3_DYNAMIC_WORK_DIR',old.ROOT/'outputs/part3_dynamic')).expanduser().resolve()
import torch
from torch import nn
import torch.nn.functional as F

class Feedback(old.Transport):
    def __init__(self):
        super().__init__()
        self.a=old.Block(23,16)
    def warmstart(self,seed=13):
        sd=torch.load(OLD/'models'/f'reg_{seed}.pt',map_location='cpu',weights_only=True)['state_dict']
        w=sd['a.net.0.weight']; nw=torch.zeros((16,23,3,3))
        nw[:,:11]=w[:,:11];nw[:,21:]=w[:,11:]
        sd['a.net.0.weight']=nw;self.load_state_dict(sd)

def feedback(pred,normal,vectors):
    """Recompute current edge energy/normals and edge-weighted remaining offsets.

    vectors: fixed RGB/SAM nearest-edge vectors (pixel minus nearest target),
    four full-resolution channels, clipped to +/-8 px. No GT is consulted.
    """
    ld=pred.clamp_min(.001).log();gx,gy=old.gradient(ld)
    strength=(torch.maximum(gx.abs(),gy.abs())-.015).relu().clamp_max(.2)
    smooth=F.avg_pool2d(F.pad(ld,(1,1,1,1),mode='replicate'),3,1)
    sx,sy=old.gradient(smooth);n=F.normalize(torch.cat([sx,sy],1),dim=1,eps=1e-4)
    pool=lambda x:F.avg_pool2d(x,4,4)
    weight=pool(strength);valid=weight/(weight+.001)
    residual=[]
    for j in (0,2):
        vec=vectors[:,j:j+2];projection=(vec*normal).sum(1,keepdim=True)/4
        distance=vec.square().sum(1,keepdim=True).sqrt()
        offset=pool(strength*projection.clamp(-2,2))/(weight+.0001)
        agreement=pool(strength*torch.exp(-distance/2))/(weight+.0001)
        residual.extend([offset*valid,agreement*valid])
    return torch.cat([pool(ld/3),pool((gx*5).clamp(-1,1)),pool((gy*5).clamp(-1,1)),pool(strength*5),pool(n),*residual],1)

def context(batch):
    rgb,base,g,m,normal,gate,edge,offset,target,distance,vectors=batch
    fixed=old.condition(rgb,base,normal,gate,edge,offset)
    return fixed,feedback(base,normal,vectors)

def velocity(model,batch,state,t,ctx,dynamic=True):
    fixed,initial=ctx
    if dynamic:
        p,_=old.render(batch[1],batch[4],batch[5],state)
        extra=feedback(p,batch[4],batch[10])
    else:extra=initial
    return model(torch.cat([fixed,extra],1),state,t)

def integrate(model,batch,steps=4,dynamic=True,ctx=None,return_path=False):
    if ctx is None:ctx=context(batch)
    state=torch.zeros_like(ctx[0][:,:1]);path=[]
    for k in range(steps):
        state=state+velocity(model,batch,state,k/steps,ctx,dynamic)/steps
        if return_path:path.append(state)
    return (state,path) if return_path else state

def loss(model,batch,role,steps):
    dynamic=role!='static_bridge';ctx=context(batch);target=batch[8]
    active=F.avg_pool2d(batch[3]*batch[5],4,4);den=active.sum().clamp_min(1)
    if role=='dynamic_rollout':matching=target.sum()*0
    else:
        t=torch.rand(len(target),device=target.device)
        source=torch.rand_like(t)<.2;t=torch.where(source,torch.zeros_like(t),t)
        tt=t[:,None,None,None];state=tt*target;vtarget=target
        if role.endswith('bridge'):
            noise=F.avg_pool2d(torch.randn_like(target),3,1,1)*3
            noise=noise.clamp(-2,2)*.15*(~source)[:,None,None,None]
            state=state+torch.sin(math.pi*tt)*noise
            vtarget=target+math.pi*torch.cos(math.pi*tt)*noise
        v=velocity(model,batch,state,t,ctx,dynamic)
        matching=((v-vtarget).square()*active).sum()/den
    state=integrate(model,batch,steps,dynamic,ctx)
    pred,disp=old.render(batch[1],batch[4],batch[5],state)
    return matching+old.warp_loss(pred,disp,batch[1],batch[2],batch[3],batch[5],batch[9],state)
