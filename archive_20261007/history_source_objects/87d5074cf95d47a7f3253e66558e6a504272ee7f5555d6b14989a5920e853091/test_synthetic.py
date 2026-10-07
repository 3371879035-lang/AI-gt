"""One bounded synthetic-only tensor run, preimport RAM admission in module."""
from pathlib import Path
import tempfile,json,hashlib
import sliced_covariance as s
def main():
    np=s.np;torch=s.torch;s.guard();rng=np.random.default_rng(19)
    x=rng.normal(size=(1200,6));residual=x[:,0]**2
    c={**s.DEFAULTS,'projection_dim':1,'slices':8}
    prep=s.Prep(x,[str(i) for i in range(6)],residual,c)
    # Symmetric response has tiny linear correlation; conditional variance
    # contains its generating axis. This is synthetic mechanism evidence only.
    direction=prep.whitening@prep.axes[:,0];alignment=float(abs(direction[0])/np.linalg.norm(direction))
    assert alignment>.9
    assert np.linalg.norm(prep.axes.T@prep.axes-np.eye(1))<1e-10
    cp={**c,'arm':'pca'};pca1=s.Prep(x,[str(i) for i in range(6)],residual,cp)
    pca2=s.Prep(x,[str(i) for i in range(6)],residual[::-1],cp)
    assert np.array_equal(pca1.axes,pca2.axes)
    alt=s.Prep(x,[str(i) for i in range(6)],residual[::-1],c)
    assert not np.allclose(prep.axes,alt.axes)
    small=x[:64,:4].copy();small[:,3]=np.arange(64)%3
    parent=np.column_stack([np.full(64,500.),np.full(64,100.)]);y=parent.copy();y[:,1]+=small[:,0]**2
    names=['a','b','c','spout_no'];cfg=dict(max_epochs=3,patience=2,batch_size=16)
    a=s.fit_predict(cfg,small[:48],y[:48],parent[:48],small[48:],parent[48:],names,2026100301,selection_y=y[48:])
    b=s.fit_predict(cfg,small[:48],y[:48],parent[:48],small[48:]*2,parent[48:],names,2026100301,selection_y=y[48:]+.1)
    assert np.array_equal(a['model'].prep.axes,b['model'].prep.axes)
    assert np.array_equal(a['prediction'][:,0],parent[48:,0])
    settings={**s.DEFAULTS,**cfg,'epochs':0}
    zero=s.fit_predict(cfg,small[:48],y[:48],parent[:48],small[48:],parent[48:],names,2026100301,selected_settings=settings)
    assert np.array_equal(zero['prediction'],parent[48:])
    settings['epochs']=2
    refit=s.fit_predict(cfg,small[:56],y[:56],parent[:56],small[56:],parent[56:],names,2026100301,selected_settings=settings)
    assert refit['model'].prep.diagnostics['fit_rows']==56
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
        path=Path(d)/'synthetic.pt';refit['model'].save(path);loaded=s.Model.load(path)
        assert np.array_equal(loaded.predict(small[56:],parent[56:]),refit['prediction'])
    q=small[56:].copy();q[:,3]=999;q[0,0]=np.nan
    assert np.isfinite(refit['model'].predict(q,parent[56:])).all()
    rejected=0
    for kw in ({},{'selected_settings':settings,'selection_y':y[56:]}):
        try:s.fit_predict(cfg,small[:56],y[:56],parent[:56],small[56:],parent[56:],names,1,**kw)
        except ValueError:rejected+=1
    assert rejected==2
    net=s.Net(3,s.DEFAULTS).double();z=torch.randn(4,3,dtype=torch.float64,requires_grad=True)
    net.head.weight.data.fill_(.1);value=net(z).sum();grad=torch.autograd.grad(value,z)[0]
    a0=z.detach().clone();b0=z.detach().clone();a0[0,0]+=1e-6;b0[0,0]-=1e-6
    fd=(net(a0).sum()-net(b0).sum())/2e-6;assert abs(float((fd-grad[0,0]).detach()))<1e-6
    report=dict(status='SYNTHETIC_ONLY_PASS',contract_groups=11,symmetric_axis_alignment=alignment,
        module_sha256=hashlib.sha256((Path(__file__).parent/'sliced_covariance.py').read_bytes()).hexdigest(),
        real_labels_models_loaded=False,real_training_started=False,generalization_benefit_established=False)
    (Path(__file__).parent/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report))
if __name__=='__main__':main()
