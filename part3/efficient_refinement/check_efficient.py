"""CPU model/geometry checks, with an optional CUDA implementation audit."""
import argparse,json,hashlib
from efficient_model import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');args=p.parse_args();setup();device='cuda'if args.gpu else'cpu'
    pipe=Pipeline('four').to(device).eval();assert pipe.alpha==.5
    assert sum(p.numel()for p in pipe.student.parameters())==118739
    assert sum(p.numel()for p in pipe.head.parameters())==119714
    base=torch.ones(1,1,32,48,device=device);base[:,:,:,24:]=2
    n,g=depth_geometry(base);cn,cg=cpu_geometry(base[0,0].cpu().numpy());assert np.abs(g[0,0].cpu().numpy()-cg).max()<.002
    z=torch.zeros(1,1,8,12,device=device);pred,d=old.render(base,n,g,z);assert torch.equal(pred,base)
    pred,d=old.render(base,n,g,torch.ones_like(z)*100);assert d.norm(dim=1).max()<=4.00001;assert torch.equal(pred[g==0],base[g==0])
    rgb=torch.rand(1,3,32,48,device=device);q=pipe.student(rgb,base);assert q.shape==(1,3,8,12)
    with torch.no_grad():prediction,disp,gate,_=head_prediction(pipe.head,rgb,base,n,g,q,.5)
    assert torch.isfinite(prediction).all();assert torch.equal(prediction[gate==0],base[gate==0])
    split=json.loads((OLD/'split.json').read_text());a,b,c=[set(split[k])for k in ['train_ids','val_ids','test_ids']];assert(len(a),len(b),len(c))==(639,156,654)and not(a&b or a&c or b&c)
    assert set(json.loads((OLD/'scale_fit.json').read_text())['fit_ids'])==a
    assert 'segment_anything'not in sys.modules
    result={'official_model':'four_13_gpu','alpha':pipe.alpha,'base_steps':4,'FM_NFE':1,'student_parameters':118739,'head_parameters':119714,'zero_identity':True,'bounded_displacement':True,'protected_identity':True,'CPU_GPU_band_audited':args.gpu,'split_disjoint':True,'scale_train_only':True,'SAM_imported':False}
    (WORK/'portable_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
