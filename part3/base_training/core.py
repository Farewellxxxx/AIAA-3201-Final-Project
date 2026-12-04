"""Conditional data-to-data FM in log metric depth, with matched regression controls."""
from pathlib import Path
import math
import torch
from torch import nn
import torch.nn.functional as F
import os
ROOT=Path(__file__).resolve().parents[2]
WORK=Path(os.environ.get('PART3_BASE_WORK_DIR',ROOT/'outputs/part3_base')).expanduser().resolve()
STEPS=(1,2,4)
SEEDS=(13,37,73)
SOURCE_SIGMAS=(0.,.02,.06)

class Block(nn.Module):
    def __init__(self,cin,cout):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.SiLU(),nn.Conv2d(cout,cout,3,padding=1),nn.SiLU())
    def forward(self,x):
        return self.net(x)

class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=Block(8,16);self.b=Block(16,32);self.c=Block(32,64);self.d=Block(64,96)
        self.e=Block(160,64);self.f=Block(96,32);self.h=Block(48,16)
        self.context=nn.Sequential(nn.Linear(10,32),nn.SiLU(),nn.Linear(32,96))
        self.out=nn.Conv2d(16,1,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        with torch.no_grad():self.a.net[0].weight[:,6:].zero_()
    def forward(self,c,state,coarse_log,t,context):
        if not torch.is_tensor(t):t=torch.full((len(state),),float(t),device=state.device)
        time=t.reshape(-1,1,1,1).expand(-1,1,*state.shape[-2:])
        a=self.a(torch.cat([c,state-coarse_log,time],1))
        b=self.b(F.avg_pool2d(a,2));c2=self.c(F.avg_pool2d(b,2))
        d=self.d(F.avg_pool2d(c2,2))+self.context(context)[:,:,None,None]
        e=self.e(torch.cat([F.interpolate(d,size=c2.shape[-2:],mode='bilinear',align_corners=False),c2],1))
        f=self.f(torch.cat([F.interpolate(e,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        h=self.h(torch.cat([F.interpolate(f,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        return self.out(h)

def gradient(x):
    return F.pad(x[:,:,:,1:]-x[:,:,:,:-1],(0,1,0,0)),F.pad(x[:,:,1:]-x[:,:,:-1],(0,0,0,1))

def condition(rgb,coarse):
    lc=coarse.clamp_min(.001).log();gx,gy=gradient(lc)
    return torch.cat([rgb-.5,lc/3,gx.clamp(-1,1),gy.clamp(-1,1)],1),lc

def depth(log_depth):
    return log_depth.clamp(math.log(.001),math.log(20.)).exp()

def geometry_loss(endpoint,g,m):
    lg=g.clamp_min(.001).log();p=depth(endpoint)
    gx,gy=gradient(lg);edges=(torch.maximum(gx.abs(),gy.abs())>.03).float()
    band=F.max_pool2d(edges,7,1,3)*m
    rel=(p.clamp(.001,10)-g).abs()/g.clamp_min(.001)
    px,py=gradient(endpoint);mx=m*F.pad(m[:,:,:,1:],(0,1,0,0));my=m*F.pad(m[:,:,1:],(0,0,0,1))
    grad_loss=((px-gx).abs()*mx+(py-gy).abs()*my).sum()/(mx+my).sum().clamp_min(1)
    return (rel*m).sum()/m.sum().clamp_min(1)+.25*(rel*band).sum()/band.sum().clamp_min(1)+.15*grad_loss,band

def objective(prediction,target,endpoint,g,m):
    geo,band=geometry_loss(endpoint,g,m);weights=m
    # Squared conditional velocity loss, not a robust surrogate for vector-field matching.
    matching=((prediction-target).square()*weights).sum()/weights.sum().clamp_min(1)
    return matching+geo

def supervised(model,rgb,coarse,g,m,context,kind):
    c,lc=condition(rgb,coarse);lg=g.clamp_min(.001).log()
    if kind=='fm':
        sigmas=torch.tensor(SOURCE_SIGMAS,device=coarse.device)
        sigma=sigmas[torch.randint(len(sigmas),(len(coarse),),device=coarse.device)]
        x0=lc+sigma[:,None,None,None]*torch.randn_like(lc)
        t=torch.rand(len(coarse),device=coarse.device)
        t=torch.where(torch.rand_like(t)<.2,torch.zeros_like(t),t)
        state=(1-t[:,None,None,None])*x0+t[:,None,None,None]*lg
        velocity=model(c,state,lc,t,context);target=lg-x0
        endpoint=state+(1-t[:,None,None,None])*velocity
        return objective(velocity,target,endpoint,g,m)
    if kind=='reg':
        delta=model(c,lc,lc,0.,context)
        return objective(delta,lg-lc,lc+delta,g,m)
    if kind=='recurrent':
        state=lc;loss=0.
        for k in range(4):
            delta=model(c,state,lc,k/4,context)
            loss=loss+objective(delta,lg-state,state+delta,g,m)/4
            # Actual model states, with stop-gradient between stages; GT is used only in losses.
            state=(state+delta/(4-k)).detach()
        return loss
    raise ValueError(kind)

@torch.no_grad()
def predict(model,rgb,coarse,context,kind,steps=4,source_sigma=0.,seed=0):
    c,lc=condition(rgb,coarse)
    if kind=='reg':return depth(lc+model(c,lc,lc,0.,context))
    state=lc.clone()
    if source_sigma:
        gen=torch.Generator(device=coarse.device).manual_seed(seed)
        state=state+source_sigma*torch.randn(state.shape,device=state.device,generator=gen)
    for k in range(steps):
        delta=model(c,state,lc,k/steps,context)
        state=state+delta/(steps if kind=='fm' else steps-k)
    return depth(state)
