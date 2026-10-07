"""Synthetic tensors only; single preimport resource admission, no waiting."""
import os,sys,pathlib,ctypes,importlib.util,json,hashlib,tempfile
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
H=pathlib.Path(__file__).resolve().parent
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
initial=free()
if initial<5.9:raise MemoryError('Preimport5.9; no wait')
spec=importlib.util.spec_from_file_location('_groupsort',H/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
import numpy as np,torch
torch.set_num_threads(1)
minimum=initial
def guard():
    global minimum
    minimum=min(minimum,free())
    if minimum<5:raise MemoryError('Reserve5GiB')
rng=np.random.default_rng(361);x=rng.normal(size=(96,4));x[:,3]=np.arange(96)%2;names=['a','b','c','spout_no'];y=np.c_[100+abs(x[:,0]),20+3*np.sin(x[:,0])+x[:,1]**2];parent=np.c_[100+abs(x[:,0]),np.full(96,25.)]
def fit(arm,epochs):return m.fit_predict({'arm':arm},x,y,parent,x[:17],parent[:17],names,91,selected_settings={**m.FIXED,'arm':arm,'epochs':epochs},callback=guard)
groups=[];a=fit('unconstrained',1);b=fit('spectral_projected',1);assert np.array_equal(a['prediction'],b['prediction']);groups.append(dict(name='identical_feasible_cold_origin',exact=True))
a=fit('unconstrained',129);b=fit('spectral_projected',129)
assert a['diagnostics']['optimizer_updates']==b['diagnostics']['optimizer_updates']==128
assert any(sum(v['projection_weight_motion'])>1e-8 for v in b['curves'][2:]);assert max(max(v['post_operator_norms']) for v in b['curves'][1:])<=1+1e-10
assert all(sum(v['projection_weight_motion'])==0 for v in a['curves'][1:]);groups.append(dict(name='actual_projection_activity_and_matched_clock',updates=128,control_max_operator=max(max(v['post_operator_norms']) for v in a['curves'][1:])))
z=torch.tensor(rng.normal(size=(41,6)),dtype=torch.float64,requires_grad=True);sort=m.group_sort(z);grad=torch.autograd.grad((sort**2).sum()/2,z)[0];assert torch.allclose(grad,z,rtol=0,atol=0);assert torch.allclose(sort.norm(dim=1),z.norm(dim=1),rtol=0,atol=1e-12);groups.append(dict(name='sorting_norm_and_gradient_preservation',exact_gradient=True))
net=b['model'].net;zz=torch.tensor(rng.normal(size=(40,net.layers[0].in_features)),dtype=torch.float64,requires_grad=True);out=net(zz);g=torch.autograd.grad(out.sum(),zz)[0];assert float(g.detach().norm(dim=1).max())<=1+1e-10
eps=1e-6;direction=torch.tensor(rng.normal(size=zz.shape),dtype=torch.float64);direction=direction/direction.norm(dim=1,keepdim=True);fd=(net(zz.detach()+eps*direction)-net(zz.detach()-eps*direction))/(2*eps);err=float((fd-(g*direction).sum(1)).detach().abs().max());assert err<1e-6
groups.append(dict(name='whole_function_Jacobian_and_FD',max_normalized_gradient=float(g.detach().norm(dim=1).max()),FD_max_error=err))
p=torch.tensor(rng.normal(size=(100,net.layers[0].in_features)),dtype=torch.float64);q=torch.tensor(rng.normal(size=p.shape),dtype=torch.float64);ratio=(net(p)-net(q)).detach().abs()/(p-q).norm(dim=1);assert float(ratio.max())<=1+1e-10;groups.append(dict(name='encoded_global_pair_inequality',observed_max_ratio=float(ratio.max())))
with tempfile.TemporaryDirectory(dir=H) as tmp:
    path=pathlib.Path(tmp)/'synthetic.pt';b['model'].save(path);rest=m.Model.load(path);assert np.array_equal(rest.predict(x[:17],parent[:17]),b['prediction'])
groups.append(dict(name='synthetic_trusted_cold_persistence',exact=True))
whole=b['model'].predict(x,parent);parts=np.vstack([b['model'].predict(v,p) for v,p in zip(np.array_split(x,4),np.array_split(parent,4))]);assert np.max(abs(whole-parts))<1e-10 and np.array_equal(whole[:,0],parent[:,0]);groups.append(dict(name='batch_and_parent_Iron',max_batch_error=float(np.max(abs(whole-parts)))))
zero=fit('spectral_projected',0);assert zero['learned_model'] is None and zero['diagnostics']['optimizer_updates']==0 and np.array_equal(zero['prediction'],parent[:17]);xp=x.copy();xp[:,0]+=10;assert m.Prep(xp,names).state()!=b['model'].prep.state();groups.append(dict(name='zero_budget_and_fit_only_prep',pass_all=True))
zd=torch.zeros((4,3),dtype=torch.float64);diag=m.constraint_diagnostics(zd,np.array([1.,3.,5.,7.]),1.,2);assert diag['pair_violation_fraction']==1 and diag['disjoint_pair_fit_MAE_lower_bound_min']>0;groups.append(dict(name='constraint_conflict_lower_bound',diagnostic_only=True,positive_lower_bound=diag['disjoint_pair_fit_MAE_lower_bound_min']))
assert b['diagnostics']['projection_SVD_rounds']==130 and b['diagnostics']['learning_operator_SVD_solves']==1040
try:m.fit_predict({'arm':'spectral_projected','learning_rate':.03},x,y,parent,x[:17],parent[:17],names,91,selected_settings={**m.FIXED,'arm':'spectral_projected','epochs':0})
except ValueError:pass
else:raise AssertionError('No config sweep')
groups.append(dict(name='finite_solver_counts_and_configuration',pass_all=True))
report=dict(status='SYNTHETIC_ONLY_PASS',source_sha256=hashlib.sha256((H/'main.py').read_bytes()).hexdigest(),initial_available_gib=initial,minimum_available_gib=minimum,native_threads=torch.get_num_threads(),groups=groups,actual_official_fits=0,official_data_or_models_loaded=False,scope='Synthetic own-refit to128updates; full selection1024 path not executed. No official efficacy or convergence proof.')
(H/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf-8');print(json.dumps(report,indent=2))
