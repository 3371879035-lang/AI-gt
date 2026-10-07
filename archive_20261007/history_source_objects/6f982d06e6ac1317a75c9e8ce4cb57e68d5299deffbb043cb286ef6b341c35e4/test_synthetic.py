import ctypes,pathlib,json,hashlib,importlib.util,time,tempfile
P=pathlib.Path(__file__).resolve().parent
class S(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
if s.avail/2**30<5.9:raise MemoryError('Synthetic admission5.9')
spec=importlib.util.spec_from_file_location('_edge_synthetic',P/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);np=m.np;t=m.torch;start=time.monotonic()
knots=t.linspace(-2.2,2.2,12,dtype=t.float64);u=t.tensor([[-.93,-.37,.17,.71,.99]],dtype=t.float64,requires_grad=True);b=m.basis(u,knots);assert t.allclose(b.sum(-1),t.ones_like(u),atol=1e-12) and int((b>0).sum(-1).max())<=4
coef=t.arange(8,dtype=t.float64);out=(b*coef).sum();g=t.autograd.grad(out,u)[0];eps=1e-6;fd=((m.basis(u.detach()+eps,knots)*coef).sum(-1)-(m.basis(u.detach()-eps,knots)*coef).sum(-1))/(2*eps);assert t.allclose(g,fd,atol=1e-8,rtol=0)
r=np.random.default_rng(22);x=r.normal(size=(96,4));x[:,3]=r.integers(3,size=96);names=['a','b','c','spout_no'];y=np.c_[400+10*x[:,0],80+3*x[:,0]+2*np.tanh(x[:,1])*x[:,2]];parent=np.c_[np.full(96,410.),np.full(96,85.)];answers={}
with tempfile.TemporaryDirectory(dir=P) as tmp:
    for arm in ('zero_edges','learned_edges'):
        v=m.fit_predict({'arm':arm},x[:72],y[:72],parent[:72],x[72:],parent[72:],names,42,selection_y=y[72:]);answers[arm]=v
        assert len(v['curves'])==122 and v['diagnostics']['optimizer_updates']==120
        full=v['learned_model'];p=pathlib.Path(tmp)/(arm+'.pt');full.save(p);prediction=full.predict(x[72:],parent[72:]);assert np.array_equal(m.Model.load(p).predict(x[72:],parent[72:]),prediction)
        assert np.array_equal(prediction[:,0],parent[72:,0]);batch=np.r_[full.predict(x[72:81],parent[72:81]),full.predict(x[81:],parent[81:])];assert np.allclose(prediction,batch,atol=1e-12,rtol=0)
        setting={**v['selected_settings'],'epochs':4};own=m.fit_predict({'arm':arm},x,y,parent,x[72:],parent[72:],names,42,selected_settings=setting);assert own['diagnostics']['fit_rows']==96 and own['diagnostics']['optimizer_updates']==3 and len(own['curves'])==5
        zero=m.fit_predict({'arm':arm},x,y,parent,x[72:],parent[72:],names,42,selected_settings={**setting,'epochs':0});assert zero['learned_model'] is None and np.array_equal(zero['prediction'],parent[72:])
    a,b=[answers[k] for k in ('zero_edges','learned_edges')];assert a['curves'][1]==b['curves'][1]
    assert a['curves'][-1]['first_spline_coef_delta']==0 and b['curves'][-1]['first_spline_coef_delta']>0
    assert max(b['diagnostics']['first_edge_gradient_norms'])>0
report=dict(status='SYNTHETIC_ONLY_PASS',contract_groups=9,source_sha256=hashlib.sha256((P/'main.py').read_bytes()).hexdigest(),initial_available_gib=s.avail/2**30,seconds=time.monotonic()-start,real_data_models_labels_loaded=False,benefit_established=False,checks=['cubic partition/local support','analytic spline gradient vs FD','identical initial functions','120 real optimizer updates','first-edge gradient/activity vs frozenzero','ownfit rebuild','origin0 no learnedmodel','learned trusted weights persistence','querybatch and Iron unchanged'])
(P/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report))
