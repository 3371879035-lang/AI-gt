"""Single bounded synthetic run; module enforces RAM admission before imports."""
from pathlib import Path
import hashlib,json,tempfile
import contractive_depth as m
def main():
    np=m.np;torch=m.torch;m.guard();cfg={**m.DEFAULTS,'width':24,'latent':8,'max_epochs':3,'patience':2,'batch_size':16}
    c0={**cfg,'arm':'one_pass'};c1={**cfg,'arm':'tied_depth'}
    torch.manual_seed(9);a=m.Net(5,c0).double();torch.manual_seed(9);b=m.Net(5,c1).double()
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    w=b.recurrent_weight();assert torch.max(torch.abs(w.T@w-.64*torch.eye(8,dtype=w.dtype)))<1e-10
    x=torch.randn(7,5,dtype=torch.float64);drive=b.encoder(x)
    z1=torch.randn(7,8,dtype=torch.float64);z2=torch.randn(7,8,dtype=torch.float64)
    f1=torch.tanh(drive+z1@w.T);f2=torch.tanh(drive+z2@w.T)
    assert bool((torch.linalg.vector_norm(f1-f2,dim=1)<=.8*torch.linalg.vector_norm(z1-z2,dim=1)+1e-10).all())
    _,trace=b.latent_state(x,diagnostics=True);motions=trace['state_motion_max']
    assert all(v<=.8*u+1e-10 for u,v in zip(motions,motions[1:]))
    b.readout[-1].weight.data.fill_(.1)
    value=b(x).sum();grad=torch.autograd.grad(value,b.skew_raw)[0]
    old=b.skew_raw[0,1].item();eps=1e-6
    with torch.no_grad():b.skew_raw[0,1]=old+eps
    plus=b(x).sum().detach()
    with torch.no_grad():b.skew_raw[0,1]=old-eps
    minus=b(x).sum().detach()
    with torch.no_grad():b.skew_raw[0,1]=old
    assert abs(float(((plus-minus)/(2*eps)-grad[0,1]).detach()))<1e-6
    rng=np.random.default_rng(21);sx=rng.normal(size=(64,4));sx[:,3]=np.arange(64)%3
    names=['a','b','c','spout_no'];p=np.column_stack([np.full(64,500.),np.full(64,90.)]);y=p.copy();y[:,1]=100+3*np.tanh(sx[:,0]+sx[:,1]*sx[:,2])
    settings={**cfg,'epochs':2};fit=m.fit_predict(cfg,sx[:48],y[:48],p[:48],sx[48:],p[48:],names,9,selected_settings=settings)
    pchanged=p[48:].copy();pchanged[:,1]=99999
    assert np.array_equal(fit['model'].predict(sx[48:],pchanged),fit['prediction'])
    assert np.array_equal(fit['prediction'][:,0],p[48:,0]);assert (fit['prediction']>0).all()
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
        path=Path(d)/'synthetic.pt';fit['model'].save(path);cold=m.Model.load(path)
        assert np.array_equal(cold.predict(sx[48:],p[48:]),fit['prediction'])
    selected=m.fit_predict(cfg,sx[:48],y[:48],p[:48],sx[48:],p[48:],names,9,selection_y=y[48:])
    refit=m.fit_predict(cfg,sx[:56],y[:56],p[:56],sx[56:],p[56:],names,9,selected_settings=selected['selected_settings'])
    assert refit['diagnostics']['fit_rows']==56
    q=sx[56:].copy();q[:,3]=999;q[0,0]=np.nan
    assert np.isfinite(refit['model'].predict(q,p[56:])).all()
    denied=0
    for kw in ({},{'selection_y':y[56:],'selected_settings':selected['selected_settings']}):
        try:m.fit_predict(cfg,sx[:56],y[:56],p[:56],sx[56:],p[56:],names,9,**kw)
        except ValueError:denied+=1
    assert denied==2
    report=dict(status='SYNTHETIC_ONLY_PASS',contract_groups=10,source_sha256=hashlib.sha256((Path(__file__).parent/'contractive_depth.py').read_bytes()).hexdigest(),
        contraction=.8,observed_initial_motion=motions[0],observed_final_motion=motions[-1],
        finite16_step_certificate=trace['fixed_point_distance_upper_bound_max'],real_data_labels_models_loaded=False,benefit_established=False)
    (Path(__file__).parent/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report))
if __name__=='__main__':main()
