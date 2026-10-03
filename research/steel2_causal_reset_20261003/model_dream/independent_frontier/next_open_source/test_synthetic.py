"""Synthetic only, one bounded run. RAM is checked before tensor import."""
from pathlib import Path
import json
import tempfile
import heredity as h

def main():
    h.guard();np=h.np;torch=h.torch
    rng=np.random.default_rng(31);x=rng.normal(size=(48,4));x[:,3]=np.arange(48)%3
    names=['a','b','c','spout_no'];p=np.column_stack([np.full(48,500.),np.full(48,100.)])
    y=p.copy();y[:,1]+=2*x[:,0]+3*x[:,0]*x[:,1]
    config=dict(arm='heredity',max_epochs=4,patience=3,batch_size=12)
    a=h.fit_predict(config,x[:36],y[:36],p[:36],x[36:],p[36:],names,13,selection_y=y[36:])
    assert np.array_equal(a['model'].predict(x,p)[:,0],p[:,0])
    net=a['model'].net
    with torch.no_grad():
        net.alpha_main[0]=-100
        _,pairs=net.gates(False)
        touches=(net.left==0)|(net.right==0)
        assert bool((pairs[touches]==0).all())
        original=net.pair_out.clone();net.pair_out.fill_(.2)
        anchor=torch.zeros((5,a['model'].prep.fields,a['model'].prep.width))
        net.main_out.zero_();net.intercept.zero_()
        assert torch.equal(net(anchor),torch.zeros(5))
        net.pair_out.copy_(original)
    # Same architecture and seed imply identical parameter graph at start.
    c0={**h.DEFAULTS,'arm':'independent'};c1={**h.DEFAULTS,'arm':'heredity'}
    torch.manual_seed(13);n0=h.Net(4,4,c0)
    torch.manual_seed(13);n1=h.Net(4,4,c1)
    assert all(torch.equal(v,n1.state_dict()[k]) for k,v in n0.state_dict().items())
    assert sum(v.numel() for v in n0.parameters())==sum(v.numel() for v in n1.parameters())
    assert torch.equal(n0(torch.randn(6,4,4)),torch.zeros(6))
    # Nontrivial pair gradients at finite parameters, no derivative assumptions.
    n1.double();n1.pair_out.data.fill_(.2);z=torch.randn(2,4,4,dtype=torch.float64,requires_grad=True)
    value=n1(z).sum();grad=torch.autograd.grad(value,z)[0];eps=1e-6
    plus=z.detach().clone();minus=z.detach().clone();plus[0,0,0]+=eps;minus[0,0,0]-=eps
    fd=(n1(plus).sum()-n1(minus).sum())/(2*eps)
    assert abs(float((fd-grad[0,0,0]).detach()))<1e-6
    # Own-fit refit receives fixed stage only, with no query labels.
    settings={**h.DEFAULTS,**config,'epochs':2}
    b=h.fit_predict(config,x[:40],y[:40],p[:40],x[40:],p[40:],names,13,selected_settings=settings)
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
        path=Path(d)/'synthetic.pt';b['model'].save(path);loaded=h.Model.load(path)
        assert np.array_equal(loaded.predict(x[40:],p[40:]),b['prediction'])
    rejected=0
    for args in ({},{'selection_y':y[40:],'selected_settings':settings}):
        try:h.fit_predict(config,x[:40],y[:40],p[:40],x[40:],p[40:],names,13,**args)
        except ValueError:rejected+=1
    assert rejected==2
    q=x[40:].copy();q[:,-1]=999
    assert np.isfinite(b['model'].predict(q,p[40:])).all()
    report=dict(status='SYNTHETIC_ONLY_PASS',contracts=10,real_data_loaded=False,real_training_started=False,
                parameter_count=sum(v.numel() for v in n0.parameters()),benefit_established=False)
    (Path(__file__).parent/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    print(json.dumps(report))

if __name__=='__main__':main()
