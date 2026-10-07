"""Synthetic-only executable contracts, single measured resource gate."""
import os,sys,ctypes,pathlib,hashlib,json,importlib.util,tempfile
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
H=pathlib.Path(__file__).resolve().parent
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
initial=free()
if initial<5.9:raise MemoryError('No waiting: preimport5.9GiB')
import numpy as np,torch
torch.set_num_threads(1)
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
m=load(H/'main.py','_adaptive');old=load(H.parent/'after_symbolic_topology_feedback/main.py','_old')
rng=np.random.default_rng(981);x=rng.normal(size=(80,4));x[:,3]=np.arange(80)%2
names=['a','b','c','spout_no'];y=np.c_[100+abs(x[:,0]),20+2*np.sin(x[:,0])+x[:,1]**2];parent=np.c_[100+abs(x[:,0]),np.full(80,25.)]
minimum=initial;groups=[]
def guard():
    global minimum
    minimum=min(minimum,free())
    if minimum<5:raise MemoryError('Runtime reserve5')
def fit(module,arm,epochs):
    return module.fit_predict({'arm':arm},x,y,parent,x[:11],parent[:11],names,9,selected_settings={**module.FIXED,'arm':arm,'epochs':epochs},callback=guard)
# Prefix through120 actual updates must match old learned graph.
a=fit(m,'uniform_transport',121);b=fit(old,'learned_edges',121)
error=float(np.max(abs(a['prediction']-b['prediction'])));assert error<1e-10
groups.append(dict(name='old_learned_120_update_parity',max_error=error))
c=fit(m,'uniform_transport',325);d=fit(m,'adaptive_transport',325)
assert np.allclose([q['fit_time_mae_min'] for q in c['curves'][:122]],[q['fit_time_mae_min'] for q in d['curves'][:122]],rtol=0,atol=1e-12)
groups.append(dict(name='paired_common_warm_clock',updates=c['diagnostics']['optimizer_updates'],events=[q['update'] for q in d['diagnostics']['knot_transport_trace']]))
ct=c['diagnostics']['knot_transport_trace'];dt=d['diagnostics']['knot_transport_trace'];assert [q['update'] for q in dt]==[121,321]
assert all(q['first']['knot_shift_max']==0 for q in ct);assert dt[0]['first']['knot_shift_max']>0
assert max(q['first']['anchor_curve_error_max'] for q in ct)<1e-10
assert all(q['first']['minimum_knot_gap']>0 and q['last']['minimum_knot_gap']>0 for q in dt)
groups.append(dict(name='actual_transport_activity',uniform_max_error=max(q['first']['anchor_curve_error_max'] for q in ct),adaptive_fit_jumps=[q['fit_Time_jump_MAE_min'] for q in dt],adaptive_anchor_errors=[q['first']['anchor_curve_error_max'] for q in dt]))
z=torch.tensor(rng.uniform(-.8,.8,size=(21,4)),dtype=torch.float64,requires_grad=True);kn=m.relocated_knots(torch.tensor(rng.uniform(-1,1,size=(80,4)),dtype=torch.float64));bb=m.basis(z,kn)
assert float((bb.sum(-1)-1).abs().max())<1e-12
weights=torch.tensor(rng.normal(size=(4,8)),dtype=torch.float64);v=(bb*weights).sum();g=torch.autograd.grad(v,z)[0];eps=1e-6
fd=((m.basis(z.detach()+eps,kn)*weights).sum(-1)-(m.basis(z.detach()-eps,kn)*weights).sum(-1))/(2*eps)
fde=float((g-fd).abs().max());assert fde<1e-5
groups.append(dict(name='nonuniform_partition_and_derivative',FD_max_error=fde))
with tempfile.TemporaryDirectory(dir=H) as tmp:
    path=pathlib.Path(tmp)/'synthetic.pt';d['model'].save(path);rest=m.Model.load(path)
    assert np.array_equal(rest.predict(x[:11],parent[:11]),d['prediction'])
    assert torch.equal(rest.net.first.knots,d['model'].net.first.knots)
groups.append(dict(name='trusted_synthetic_persistence',exact=True))
whole=d['model'].predict(x,parent);chunks=np.vstack([d['model'].predict(v,p) for v,p in zip(np.array_split(x,4),np.array_split(parent,4))]);assert np.max(abs(whole-chunks))<1e-10;assert np.array_equal(whole[:,0],parent[:,0])
groups.append(dict(name='batch_and_Iron_preservation',max_error=float(np.max(abs(whole-chunks)))))
zero=fit(m,'adaptive_transport',0);assert zero['learned_model'] is None and zero['diagnostics']['optimizer_updates']==0 and np.array_equal(zero['prediction'],parent[:11])
changed=x.copy();changed[:,0]+=5;prep=m.Prep(changed,names);assert prep.state()!=d['model'].prep.state()
groups.append(dict(name='zero_budget_and_ownfit_prep',zero_no_model=True,prep_rebuild=True))
flat=[dict(fit_time_mae_min=3.)]*500;assert m.empirical_stationarity(flat,[.0001]*480);assert not m.empirical_stationarity(flat,[.1]*480);assert not m.empirical_stationarity([dict(fit_time_mae_min=3-i*.01) for i in range(500)],[.0001]*480)
assert len(range(121,1601,200))==8
groups.append(dict(name='stationarity_and_finite_clock',selection_rule_contract=True,certified_convergence=False,max_events_per_fit=8))
assert all(q['optimizer_spline_moments_reset'] and not q['query_population_used'] and not q['official_targets_used_in_transport'] for q in dt+ct)
try:m.fit_predict({'arm':'adaptive_transport','learning_rate':.1},x,y,parent,x[:11],parent[:11],names,9,selected_settings={**m.FIXED,'arm':'adaptive_transport','epochs':0})
except ValueError:pass
else:raise AssertionError('No parameter rescue')
groups.append(dict(name='transport_legality_and_fixed_configuration',pass_all=True))
report=dict(status='SYNTHETIC_ONLY_PASS',source_sha256=hashlib.sha256((H/'main.py').read_bytes()).hexdigest(),initial_available_gib=initial,minimum_available_gib=minimum,native_threads=torch.get_num_threads(),groups=groups,official_data_loaded=False,scope='Ownfit synthetic path to324updates/two transports; pure stationarity contracts. No real effect proof or synthetic selection convergence claim.')
(H/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf-8');print(json.dumps(report,indent=2))
