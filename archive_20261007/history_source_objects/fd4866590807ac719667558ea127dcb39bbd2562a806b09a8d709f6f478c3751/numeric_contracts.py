"""FD valid for leaves/weights; surrogate VJP contract for hard splits."""
import pathlib,json
import leaf_competition as m
import numpy as np
import torch
HERE=pathlib.Path(__file__).resolve().parent

def checks_on_net(net,q):
    net.zero_grad();value=net(q)[0].mean();value.backward();results={}
    for name in ('leaf','leaf_weight'):
        p=getattr(net,name);j=int(p.grad.abs().argmax());analytic=float(p.grad.flatten()[j]);eps=1e-5;old=float(p.detach().flatten()[j])
        with torch.no_grad():p.flatten()[j]=old+eps
        plus=float(net(q)[0].mean().detach())
        with torch.no_grad():p.flatten()[j]=old-eps
        minus=float(net(q)[0].mean().detach())
        with torch.no_grad():p.flatten()[j]=old
        numeric=(plus-minus)/(2*eps);error=abs(analytic-numeric);tolerance=1e-7+1e-5*abs(analytic)
        if error>tolerance:raise AssertionError(name+' FD')
        results[name]=dict(analytic=analytic,finite_difference=numeric,error=error,tolerance=tolerance)
    # Routing outputs are discontinuous: compare the documented STE VJP,
    # never pretend true finite differences should match surrogate gradients.
    selector=net.selectors.detach().clone().requires_grad_(True);threshold=net.thresholds.detach().clone().requires_grad_(True);prob=selector.softmax(-1);chosen=prob+(torch.nn.functional.one_hot(prob.argmax(-1),prob.shape[-1])-prob).detach();margin=torch.einsum('bf,enf->ben',q,chosen)-(threshold*chosen).sum(-1)[None];soft=.5+.5*margin/(1+margin.abs());right=soft+((margin>0).to(soft.dtype)-soft).detach();route=m.path_mass(right,net.c['depth']);member=torch.einsum('bel,el->be',route,net.leaf.detach());logit=torch.einsum('bel,el->be',route,net.leaf_weight.detach());weight=(logit*(net.c['arm']=='competition')).softmax(-1);(weight*member).sum(1).mean().backward()
    for name,other in [('selectors',selector),('thresholds',threshold)]:
        error=float((getattr(net,name).grad-other.grad).abs().max())
        if error>1e-12:raise AssertionError(name+' surrogate VJP')
        results[name+'_surrogate_VJP']=dict(error=error,not_true_hard_derivative=True)
    return results

def main():
    z=np.random.default_rng(4).normal(size=(23,5)).astype(np.float32);net=m.Net(z,{**m.DEFAULTS,'trees':5,'depth':2},9).double()
    with torch.no_grad():net.leaf_weight.copy_(torch.randn_like(net.leaf_weight)*.2)
    results=checks_on_net(net,torch.from_numpy(z).double());(HERE/'NUMERIC_REPORT.json').write_text(json.dumps(dict(status='PASS',count=len(results),synthetic_only=True,results=results),indent=2)+'\n','utf-8');print(json.dumps(dict(status='PASS',count=len(results))))
if __name__=='__main__':main()
