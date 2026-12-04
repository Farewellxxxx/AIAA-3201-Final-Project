"""Direction C: conditional FM on bounded normal-displacement control lattices."""
from pathlib import Path
import math
import torch
from torch import nn
import torch.nn.functional as F
from locations import WORK,ROOT,CODE
MAX_PIXELS=4.;BAND_PIXELS=8.;CELL=4;STEPS=(1,2,4);SEEDS=(13,37,73)
_GRID={}
def grid(base):
    h,w=base.shape[-2:];key=(h,w,str(base.device))
    if key not in _GRID:
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=base.device),torch.linspace(-1,1,w,device=base.device),indexing='ij');_GRID[key]=torch.stack([xx,yy],-1)[None]
    return _GRID[key].expand(len(base),-1,-1,-1)
def identity_sample(base):return F.grid_sample(base,grid(base),align_corners=True,padding_mode='border')
def gradient(x):return F.pad(x[:,:,:,1:]-x[:,:,:,:-1],(0,1,0,0)),F.pad(x[:,:,1:]-x[:,:,:-1],(0,0,0,1))
def render(base,normal,gate,state,identity=None):
    normal=F.normalize(normal,dim=1,eps=1e-6)
    a=F.interpolate(state,size=base.shape[-2:],mode='bilinear',align_corners=False).clamp(-1,1)
    displacement=MAX_PIXELS*a*gate*normal
    h,w=base.shape[-2:];scale=torch.tensor([2/(w-1),2/(h-1)],device=base.device)[None,None,None]
    sampling=grid(base)+displacement.permute(0,2,3,1)*scale
    warped=F.grid_sample(base,sampling,align_corners=True,padding_mode='border')
    if identity is None:identity=identity_sample(base)
    # Correct numerical identity-sampling drift while retaining the derivative at zero displacement.
    prediction=torch.where(gate>0,base+(warped-identity),base)
    return prediction.clamp_min(.001),displacement

def condition(rgb,base,normal,gate,sam_edge,sam_offset,use_sam=True):
    normal=F.normalize(normal,dim=1,eps=1e-6);ld=base.clamp_min(.001).log();gx,gy=gradient(ld)
    if not use_sam:sam_edge=torch.zeros_like(sam_edge);sam_offset=torch.zeros_like(sam_offset)
    full=torch.cat([rgb-.5,ld/3,(gx*5).clamp(-1,1),(gy*5).clamp(-1,1),sam_edge,gate,normal],1)
    return torch.cat([F.avg_pool2d(full,CELL,CELL),sam_offset],1)
class Block(nn.Module):
    def __init__(self,ci,co):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(ci,co,3,padding=1),nn.SiLU(),nn.Conv2d(co,co,3,padding=1),nn.SiLU())
    def forward(self,x):return self.net(x)
class Transport(nn.Module):
    def __init__(self):
        super().__init__();self.a=Block(13,16);self.b=Block(16,32);self.c=Block(32,64);self.d=Block(96,32);self.e=Block(48,16);self.out=nn.Conv2d(16,1,1);self.offset_strength=nn.Parameter(torch.tensor(0.))
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        with torch.no_grad():self.a.net[0].weight[:,11:].zero_()
    def forward(self,c,state,t):
        if not torch.is_tensor(t):t=torch.full((len(state),),float(t),device=state.device)
        time=t.reshape(-1,1,1,1).expand(-1,1,*state.shape[-2:]);a=self.a(torch.cat([c,state,time],1));b=self.b(F.avg_pool2d(a,2));d=self.c(F.avg_pool2d(b,2));e=self.d(torch.cat([F.interpolate(d,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1));f=self.e(torch.cat([F.interpolate(e,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1));return self.out(f)+self.offset_strength*c[:,10:11]

def integrate(model,c,steps=4):
    state=torch.zeros_like(c[:,:1])
    for k in range(steps):state=state+model(c,state,k/steps)/steps
    return state
@torch.no_grad()
def infer(model,c,kind='fm',steps=4):
    if kind=='reg':return model(c,torch.zeros_like(c[:,:1]),0.)
    return integrate(model,c,steps)

def warp_loss(prediction,displacement,base,g,m,gate,edge_distance,state):
    w=m*gate;den=w.sum().clamp_min(1);lg=g.clamp_min(.001).log();lp=prediction.clamp_min(.001).log();px,py=gradient(lp);gx,gy=gradient(lg)
    rel=(prediction.clamp(.001,10)-g).abs()/g.clamp_min(.001)
    signed=(px-gx).abs()+(py-gy).abs()
    strength=(torch.maximum(px.abs(),py.abs())-.015).relu()
    alignment=(strength*edge_distance*w).sum()/(strength*w).sum().clamp_min(1e-4)
    sx,sy=gradient(state);active=F.avg_pool2d(w,CELL,CELL)
    tv=((sx.abs()+sy.abs())*active).sum()/active.sum().clamp_min(1)
    magnitude=(state.square()*active).sum()/active.sum().clamp_min(1)
    ux,uy=displacement[:,:1],displacement[:,1:];uxx,uxy=gradient(ux);uyx,uyy=gradient(uy);jac=(1+uxx)*(1+uyy)-uxy*uyx
    folding=((.1-jac).relu()*w).sum()/den
    return .5*(rel*w).sum()/den+2*(signed*w).sum()/den+.1*alignment+.003*tv+.001*magnitude+.01*folding

def training_loss(model,batch,kind,use_sam,rollout_steps):
    rgb,base,g,m,normal,gate,sam_edge,sam_offset,target,distance=batch
    c=condition(rgb,base,normal,gate,sam_edge,sam_offset,use_sam);zero=torch.zeros_like(target);active=F.avg_pool2d(m*gate,CELL,CELL);norm=active.sum().clamp_min(1)
    if kind=='reg':
        state=model(c,zero,0.);matching=((state-target).square()*active).sum()/norm
    elif kind=='fm':
        t=torch.rand(len(base),device=base.device);t=torch.where(torch.rand_like(t)<.2,torch.zeros_like(t),t)
        velocity=model(c,t[:,None,None,None]*target,t)
        matching=((velocity-target).square()*active).sum()/norm
        state=integrate(model,c,rollout_steps)
    else:
        state=integrate(model,c,rollout_steps);matching=state.sum()*0
    p,disp=render(base,normal,gate,state)
    return matching+warp_loss(p,disp,base,g,m,gate,distance,state)
