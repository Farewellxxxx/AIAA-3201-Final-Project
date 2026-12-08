"""Training-only SAM feature distillation; tensor-resident depth refinement."""
import os,sys,math,json
from pathlib import Path
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent/'boundary_transport'))
import core as old
import torch,numpy as np,cv2
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
import frozen_core as frozen
from locations import ROOT,DATA,LABELS,raw_depth
OLD=old.WORK
WORK=Path(os.environ.get('PART3_EFFICIENT_WORK_DIR',ROOT/'outputs/part3_efficient')).expanduser().resolve()
SCALE=.9388526159048554

def setup():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False

def gaussian(x,sigma=1.,radius=4):
    v=torch.arange(-radius,radius+1,device=x.device,dtype=x.dtype);v=torch.exp(-v.square()/(2*sigma*sigma));v=v/v.sum()
    x=F.conv2d(F.pad(x,(radius,radius,0,0),mode='reflect'),v[None,None,None,:])
    return F.conv2d(F.pad(x,(0,0,radius,radius),mode='reflect'),v[None,None,:,None])

@torch.no_grad()
def depth_geometry(base):
    """Exact bounded Euclidean search: nearest edge per row, then +/-8 rows.

    The result is exact within the active8px band. Normals outside it are zero
    in both the CPU and GPU variants. Ties prefer low x then low y (SciPy EDT).
    """
    ld=base.clamp_min(.001).log();threshold=float(np.float32(math.expm1(.03)))
    ex=(base[:,:,:,1:]-base[:,:,:,:-1]).abs()>threshold*torch.minimum(base[:,:,:,1:],base[:,:,:,:-1])
    ey=(base[:,:,1:]-base[:,:,:-1]).abs()>threshold*torch.minimum(base[:,:,1:],base[:,:,:-1])
    edge=F.pad(ex,(0,1,0,0))|F.pad(ey,(0,0,0,1))
    edge[:,:,:8]=False;edge[:,:,-8:]=False;edge[:,:,:,:8]=False;edge[:,:,:,-8:]=False
    b,_,h,w=base.shape;x=torch.arange(w,device=base.device,dtype=torch.int32).view(1,1,1,w).expand_as(edge)
    left=torch.cummax(torch.where(edge,x,-10000),-1).values
    right=torch.flip(torch.cummin(torch.flip(torch.where(edge,x,10000),[-1]),-1).values,[-1])
    nx=torch.where(x-left<=right-x,left,right);dx2=(x-nx).square();dx2=torch.where((nx>=0)&(nx<w),dx2,100000000)
    xx=F.pad(nx,(0,0,8,8));dd=F.pad(dx2,(0,0,8,8),value=100000000)
    y=torch.arange(h,device=base.device,dtype=torch.int32).view(1,1,h,1).expand_as(edge)
    scores=[];xs=[];ys=[]
    for dy in range(-8,9):
        cx=xx[:,:,8+dy:8+dy+h];cy=y+dy;d2=dd[:,:,8+dy:8+dy+h]+dy*dy
        score=d2.to(torch.int64)*(h*w+1)+cx.clamp(0,w-1).to(torch.int64)*h+cy.clamp(0,h-1)
        scores.append(score);xs.append(cx);ys.append(cy)
    ix=torch.stack(scores,0).argmin(0,keepdim=True)
    sx=torch.stack(xs,0).gather(0,ix)[0].clamp(0,w-1);sy=torch.stack(ys,0).gather(0,ix)[0].clamp(0,h-1)
    dist=((x-sx).float().square()+(y-sy).float().square()).sqrt()
    # No source edge in the bounded search must never create a gate.
    valid=torch.stack([dd[:,:,8+dy:8+dy+h]+dy*dy for dy in range(-8,9)],0).amin(0)<64
    full=((8-dist)/2).clamp(0,1)*valid
    full[:,:,:8]=0;full[:,:,-8:]=0;full[:,:,:,:8]=0;full[:,:,:,-8:]=0
    smooth=gaussian(ld);dx=F.pad((smooth[:,:,:,2:]-smooth[:,:,:,:-2])/2,(1,1,0,0));dy=F.pad((smooth[:,:,2:]-smooth[:,:,:-2])/2,(0,0,1,1))
    length=(dx.square()+dy.square()).sqrt().clamp_min(1e-6)
    normals=torch.cat([dx/length,dy/length],1);flat=(sy*w+sx).long().flatten(2).expand(-1,2,-1)
    normal=normals.flatten(2).gather(2,flat).reshape(b,2,h,w)
    normal=torch.where(full>0,normal,torch.zeros_like(normal))
    return normal.half().float(),full.half().float()

def cpu_geometry(base):
    ld=np.log(base.clip(.001));threshold=np.float32(math.expm1(.03))
    ex=np.abs(base[:,1:]-base[:,:-1])>threshold*np.minimum(base[:,1:],base[:,:-1])
    ey=np.abs(base[1:]-base[:-1])>threshold*np.minimum(base[1:],base[:-1])
    edge=np.pad(ex,((0,0),(0,1)))|np.pad(ey,((0,1),(0,0)));edge[:8]=False;edge[-8:]=False;edge[:,:8]=False;edge[:,-8:]=False
    if not edge.any():return np.zeros((2,*base.shape),np.float32),np.zeros_like(base)
    distance,near=distance_transform_edt(~edge,return_indices=True);smooth=cv2.GaussianBlur(ld,(0,0),1);dy,dx=np.gradient(smooth);length=np.sqrt(dx*dx+dy*dy).clip(1e-6)
    normal=np.stack([(dx/length)[tuple(near)],(dy/length)[tuple(near)]])
    full=np.clip((8-distance)/2,0,1).astype(np.float32);full[:8]=0;full[-8:]=0;full[:,:8]=0;full[:,-8:]=0
    normal=np.where(full[None]>0,normal,0)
    return normal.astype(np.float16).astype(np.float32),full.astype(np.float16).astype(np.float32)

def global_context(rgb,coarse):
    color=rgb.flatten(2);ld=coarse.clamp_min(.001).log().flatten(2)
    q=torch.quantile(ld,torch.tensor([.1,.9],device=ld.device),dim=-1).permute(1,2,0).flatten(1)
    return torch.cat([color.mean(2),color.std(2,correction=0),ld.mean(2)/3,ld.std(2,correction=0)/3,q/3],1)

class Base(nn.Module):
    def __init__(self,kind='four'):
        super().__init__();self.kind=kind;self.net=frozen.Refiner()
        path=OLD/'references/base_recurrent_13.pt' if kind=='four' else WORK/'references/base_reg_13.pt'
        self.net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
    @torch.no_grad()
    def forward(self,rgb,raw):
        coarse=raw*SCALE;ctx=global_context(rgb,coarse)
        return frozen.predict(self.net,rgb,coarse,ctx,'recurrent' if self.kind=='four' else 'reg',4 if self.kind=='four' else 1)

def student_input(rgb,base):
    ld=base.clamp_min(.001).log();gx,gy=old.gradient(ld)
    return F.avg_pool2d(torch.cat([rgb-.5,ld/3,(gx*5).clamp(-1,1),(gy*5).clamp(-1,1)],1),4,4)

class Student(nn.Module):
    """Predict pooled SAM boundary, support probability, signed normal offset."""
    def __init__(self):
        super().__init__();self.a=old.Block(6,16);self.b=old.Block(16,32);self.c=old.Block(32,64);self.d=old.Block(96,32);self.e=old.Block(48,16);self.out=nn.Conv2d(16,3,1)
        nn.init.zeros_(self.out.weight);self.out.bias.data.copy_(torch.tensor([-2.,1.,0.]))
    def forward(self,rgb,base):
        a=self.a(student_input(rgb,base));b=self.b(F.avg_pool2d(a,2));c=self.c(F.avg_pool2d(b,2))
        d=self.d(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        e=self.e(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1));q=self.out(e)
        return torch.cat([q[:,:2].sigmoid(),q[:,2:3].tanh()],1)

def distilled_condition(rgb,base,normal,full,q):
    gate=full*F.interpolate(q[:,1:2],size=base.shape[-2:],mode='bilinear',align_corners=False)
    normal=F.normalize(normal,dim=1,eps=1e-6);c=torch.cat([student_input(rgb,base),q[:,:1],F.avg_pool2d(gate,4,4),F.avg_pool2d(normal,4,4),q[:,2:3]],1)
    return c,gate

def head_prediction(head,rgb,base,normal,full,q,alpha=1.):
    c,gate=distilled_condition(rgb,base,normal,full,q);state=head(c,torch.zeros_like(c[:,:1]),0.)
    pred,disp=old.render(base,normal,gate,state*alpha)
    return pred,disp,gate,state

class Pipeline(nn.Module):
    def __init__(self,kind='four',seed=13):
        super().__init__();self.kind=kind;self.base=Base(kind);self.student=Student();self.head=old.Transport()
        self.student.load_state_dict(torch.load(WORK/'models/student.pt',map_location='cpu',weights_only=True)['state_dict'])
        self.head.load_state_dict(torch.load(WORK/'models'/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True)['state_dict'])
        self.alpha=json.loads((WORK/'evaluation/selection_frozen.json').read_text())['methods'][f'{kind}_{seed}']['alpha']
    @torch.no_grad()
    def forward(self,rgb,raw,geometry='gpu',alpha=None):
        base=self.base(rgb,raw)
        if geometry=='gpu':normal,full=depth_geometry(base)
        else:
            n,g=cpu_geometry(base[0,0].cpu().numpy());normal=torch.from_numpy(n[None]).to(base.device);full=torch.from_numpy(g[None,None]).to(base.device)
        q=self.student(rgb,base);p,d,g,a=head_prediction(self.head,rgb,base,normal,full,q,self.alpha if alpha is None else alpha)
        return p,{'base':base,'normal':normal,'full':full,'gate':g,'displacement':d,'student':q,'state':a}
