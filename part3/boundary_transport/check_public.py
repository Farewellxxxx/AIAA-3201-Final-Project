"""Meaningful CPU checks; no datasets, SAM or foundation checkpoints needed."""
import json,hashlib
import numpy as np,torch
from core import *

def main():
    torch.set_num_threads(2);torch.manual_seed(13);h,w=32,48
    base=(1+torch.arange(w).float()/10)[None,None,None].expand(1,1,h,w).clone()
    normal=torch.zeros(1,2,h,w);normal[:,0]=1;gate=torch.zeros_like(base);gate[:,:,8:-8,8:-8]=1;zero=torch.zeros(1,1,h//4,w//4)
    p,d=render(base,normal,gate,zero);assert torch.equal(p,base)
    state=zero.clone().requires_grad_();p,_=render(base,normal,gate,state);target,_=render(base,normal,gate,torch.ones_like(zero)*.25)
    (p-target).square().sum().backward();assert state.grad.abs().sum()>0
    shifted,_=render(base,normal,gate,torch.ones_like(zero)*.25);active=gate.bool();assert torch.allclose(shifted[active],(base+.1)[active],atol=2e-6,rtol=1e-6)
    p,d=render(base,normal,gate,torch.ones_like(zero)*10);assert d.norm(dim=1).max()<=4.000001;assert torch.equal(p[~active],base[~active])
    model=Transport();ck=torch.load(WORK/'models/fm_13.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['state_dict']);assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    split=json.loads((WORK/'split.json').read_text());a,b,c=[set(split[k]) for k in ['train_ids','val_ids','test_ids']]
    assert (len(a),len(b),len(c))==(639,156,654) and not(a&b or a&c or b&c)
    fit=set(json.loads((WORK/'scale_fit.json').read_text())['fit_ids']);assert fit==a
    report={'exact_zero_identity':True,'nonzero_identity_gradient':True,'one_pixel_translation':True,'bounded_displacement':True,'protected_identity':True,'split_disjoint':True,'scale_fit_train_only':True,'main_weights_loaded':True}
    (WORK/'portable_checks.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
