"""Per-image original warp objective, vectorized without cross-image coupling."""
from efficient_model import *

def losses(prediction,displacement,g,m,gate,distance,state):
    dims=(1,2,3);w=m*gate;den=w.sum(dims).clamp_min(1);lg=g.clamp_min(.001).log();lp=prediction.clamp_min(.001).log();px,py=old.gradient(lp);gx,gy=old.gradient(lg)
    rel=(prediction.clamp(.001,10)-g).abs()/g.clamp_min(.001);signed=(px-gx).abs()+(py-gy).abs();strength=(torch.maximum(px.abs(),py.abs())-.015).relu()
    alignment=(strength*distance*w).sum(dims)/(strength*w).sum(dims).clamp_min(1e-4)
    sx,sy=old.gradient(state);active=F.avg_pool2d(w,4,4);ad=active.sum(dims).clamp_min(1)
    tv=((sx.abs()+sy.abs())*active).sum(dims)/ad;magnitude=(state.square()*active).sum(dims)/ad
    ux,uy=displacement[:,:1],displacement[:,1:];uxx,uxy=old.gradient(ux);uyx,uyy=old.gradient(uy);jac=(1+uxx)*(1+uyy)-uxy*uyx
    folding=((.1-jac).relu()*w).sum(dims)/den
    return .5*(rel*w).sum(dims)/den+2*(signed*w).sum(dims)/den+.1*alignment+.003*tv+.001*magnitude+.01*folding

def optimize_batch(base,normal,full,g,m,distance,iterations=60):
    state=torch.zeros((len(base),1,base.shape[-2]//4,base.shape[-1]//4),device=base.device,requires_grad=True);opt=torch.optim.Adam([state],lr=.08);identity=old.identity_sample(base)
    with torch.no_grad():
        p,d=old.render(base,normal,full,state,identity);best=losses(p,d,g,m,full,distance,state);chosen=state.detach().clone()
    for k in range(iterations):
        p,d=old.render(base,normal,full,state,identity);value=losses(p,d,g,m,full,distance,state).sum();opt.zero_grad();value.backward();opt.step()
        with torch.no_grad():
            state.clamp_(-1,1);p,d=old.render(base,normal,full,state,identity);v=losses(p,d,g,m,full,distance,state);better=v<best
            chosen=torch.where(better[:,None,None,None],state.detach(),chosen);best=torch.minimum(best,v)
    return chosen,best
