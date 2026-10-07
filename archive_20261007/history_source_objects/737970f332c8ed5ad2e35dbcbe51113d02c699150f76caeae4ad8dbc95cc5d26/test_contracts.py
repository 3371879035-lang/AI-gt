"""Bounded generated-synthetic and stdlib evidence, never official data IO."""
import os,pathlib,importlib.util,json,hashlib,math,copy,types,tempfile,ctypes
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
P=pathlib.Path(__file__).resolve().parent
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
wrapper=load('_source_wrapper',P/'main.py');groups=[]
try:wrapper._backend()
except FileNotFoundError:pass
else:raise AssertionError('Absent ROOT_GATE permitted numerical backend')
groups.append('root_gate_absent_fails_before_numeric_backend')
r=load('_rule_stdlib',P/'gradient_rule.py');state={};f=r.update_coefficients(state,{'a':(2.,200.)});assert math.isclose(f['a'],.307,abs_tol=1e-14)
groups.append('author_default_formula_reduces_100fold_aux_norm')
f=r.update_coefficients(state,{'a':(4.,100.)});assert math.isclose(state['a'][0],.58,abs_tol=1e-14) and math.isclose(state['a'][1],28.,abs_tol=1e-14)
groups.append('per_minibatch_ema_exact_recurrence')
zero={};assert r.update_coefficients(zero,{'z':(0.,0.)})['z']==1.
assert math.isclose(r.update_coefficients({}, {'z':(0.,3.)})['z'],.3,abs_tol=1e-14)
groups.append('zero_norms_finite_and_zero_main_preserves_30percent_aux_bootstrap')
saved=copy.deepcopy(state)
try:r.update_coefficients(state,{'a':(float('nan'),1.)})
except ValueError:pass
else:raise AssertionError('NaN')
assert state==saved
try:r.update_coefficients(state,{'other':(1.,1.)})
except ValueError:pass
else:raise AssertionError('Schema')
groups.append('invalid_stats_fail_without_mutating_ownfit_state')
left={};right={};r.update_coefficients(left,{'x':(1.,20.)});r.update_coefficients(right,{'x':(7.,3.)});assert left!=right
groups.append('independent_fresh_selection_refit_state')
# Fake backend tests actual wrapper field boundaries without any numeric import.
fake=types.SimpleNamespace(DEFAULTS={'arm':'raw_shared'},calls=[])
def fakefit(config,x,y,parent,qx,qp,names,seed,selection_y=None,selected_settings=None,callback=None):
 assert selection_y is None;fake.calls.append((seed,copy.deepcopy(selected_settings)))
 return dict(prediction=qp,selected_settings=selected_settings,curves=[dict(epoch=0),dict(epoch=26)],diagnostics=dict(actual_passes=26))
fake.fit_predict=fakefit;wrapper._cached=fake
for truth in [[[1.,6.],[1.,7.]],[[1.,13.],[1.,14.]]]:wrapper.fit_predict({'arm':'raw_shared'},[],[],[],[],[[1.,7.],[1.,8.]],[],2026100307,selection_y=truth)
assert fake.calls[0]==fake.calls[1]
groups.append('wrapper_inner_truth_changes_only_metric_not_backend_clock')
try:wrapper.fit_predict({'arm':'raw_shared'},[],[],[],[],[],[],2026100307,selected_settings={'arm':'raw_shared','epochs':25})
except ValueError:pass
else:raise AssertionError('Clock')
groups.append('wrapper_frozen_clock_no_earlystop_reselection')
# Resource check precedes torch import. This is finite synthetic CPU1 only.
class MS(ctypes.Structure):
 _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
ms=MS();ms.length=ctypes.sizeof(ms)
assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms));assert ms.avail/2**30>=5.9
import psutil
busy=sum(psutil.cpu_percent(interval=.2,percpu=True))/100
assert busy+1<=20
import torch,numpy as np
torch.set_num_threads(1);torch.set_num_interop_threads(1)
backend=load('_synthetic_owned_backend',P/'adapter/main.py');g=backend.g;gr=backend.gr
assert torch.get_num_threads()==1 and torch.get_num_interop_threads()==1
groups.append('synthetic_preimport5p9_cpu20_native1')
torch.manual_seed(2026100307);net=g.PhysicalCompanionNet(4,width=6,neighbors=3,auxiliary_shared_gradient=True)
x=torch.randn(8,4);labels=torch.arange(8,dtype=torch.float32).reshape(-1,1)/8;mask=torch.eye(8,dtype=torch.bool)
a,b=net(x,x,labels,mask,return_aux=True);assert torch.equal(a,net(x,x,labels,mask))
# Make decoder nonzero to exercise both shared gradient routes in actual graph.
with torch.no_grad():net.decoder[-1].weight.fill_(.1)
a,b=net(x,x,labels,mask,return_aux=True);main,aux=g.physical_losses(a,b,torch.arange(8,dtype=torch.float64)+10,torch.full((8,),12.,dtype=torch.float64),12.,2.,13.5)
parameters=list(net.parameters());expected=torch.autograd.grad(main+aux,parameters,retain_graph=True);rawstate={};route=gr.compose_shared_gradients(net,main,aux,rawstate,False)
assert all(torch.allclose(p.grad,e,rtol=2e-6,atol=2e-7) for p,e in zip(parameters,expected));assert route['training_vjps']==2 and route['extra_diagnostic_vjps']==0
groups.append('raw_two_VJP_composition_matches_same_loss_backward_with_float_tolerance')
a,b=net(x,x,labels,mask,return_aux=True);main,aux=g.physical_losses(a,b,torch.arange(8,dtype=torch.float64)+10,torch.full((8,),12.,dtype=torch.float64),12.,2.,13.5)
ms=torch.autograd.grad(main,parameters,retain_graph=True,allow_unused=True);ass=torch.autograd.grad(aux,parameters,retain_graph=True,allow_unused=True)
route=gr.compose_shared_gradients(net,main,aux,{},True)
for (name,p),m,v in zip(net.named_parameters(),ms,ass):
 mv=torch.zeros_like(p) if m is None else m;av=torch.zeros_like(p) if v is None else v
 coefficient=route['auxiliary_factors'].get(name,1.)
 assert torch.allclose(p.grad,mv+coefficient*av,rtol=2e-6,atol=2e-7)
 if name.split('.')[0] not in gr.SHARED:assert coefficient==1.
groups.append('treatment_scales_aux_only_per_shared_tensor_private_heads_unchanged')
assert torch.equal(net(x,x,labels,mask),net(x,x,labels,mask));assert all(not (i==j).any() for i,j in zip(net(x,x,labels,mask,return_trace=True)[1]['indices'],torch.arange(8).reshape(-1,1)))
groups.append('serving_ignores_gradient_policy_and_fit_support_self_exclusion')
# Two small generated fits test real backend control/treatment lifecycle, not official fit.
names=['field'+str(i) for i in range(21)]+['spout_no'];rng=np.random.default_rng(8);fx=rng.normal(size=(14,22));fx[:,-1]=np.arange(14)%3;qx=rng.normal(size=(4,22));qx[:,-1]=np.arange(4)%3
fy=np.stack([100+fx[:,0],20+fx[:,1]],1);fp=np.stack([np.full(14,100.),np.full(14,20.)],1);qp=np.tile([100.,20.],(4,1));results={}
for arm in ('raw_shared','metabalance_shared'):
 settings={**backend.DEFAULTS,'arm':arm,'epochs':26}
 result=backend.fit_predict({'arm':arm},fx,fy,fp,qx,qp,names,2026100307,selection_y=None,selected_settings=settings)
 assert result['diagnostics']['actual_passes']==26 and result['diagnostics']['optimizer_updates']==26 and result['diagnostics']['training_loss_vjps']==52
 assert result['diagnostics']['extra_gradient_probe_vjps']==0 and result['selected_settings']['epochs']==26
 assert all('selection_time_mae_min' not in row for row in result['curves'])
 assert np.array_equal(result['prediction'][:,0],qp[:,0]);assert np.isfinite(result['prediction']).all() and (result['prediction']>0).all()
 with tempfile.TemporaryDirectory(dir=P) as temp:
  path=pathlib.Path(temp)/'synthetic.pt';result['model'].save(path);loaded=backend.Model.load(path);assert np.array_equal(loaded.predict(qx,qp),result['prediction'])
  bad=torch.load(path,map_location='cpu',weights_only=False);bad['epoch']=25;torch.save(bad,path)
  try:backend.Model.load(path)
  except ValueError:pass
  else:raise AssertionError('Cold accepted wrong clock')
 results[arm]=result
assert results['raw_shared']['diagnostics']['initial_parameter_sha256']==results['metabalance_shared']['diagnostics']['initial_parameter_sha256']
assert results['raw_shared']['diagnostics']['permutation_hashes']==results['metabalance_shared']['diagnostics']['permutation_hashes']
assert list(results['raw_shared']['model'].net.state_dict())==list(results['metabalance_shared']['model'].net.state_dict())
groups.append('two_toy_fits_same_graph_params_init_shuffle_fixed26_real_gradient_integration')
groups.append('toy_inprocess_save_reload_exact_no_fit_on_reload_not_actual_fresh_child')
# Query feature changes do not affect fitted states or coefficients because backend only
# evaluates them after fitting; the SOURCE loop never computes a query target loss.
assert 'selection_y=None' in (P/'main.py').read_text('utf-8') and 'Backend receives no inner truth and exactly26 epochs' in (P/'adapter/main.py').read_text('utf-8')
assert not (P/'ROOT_GATE.json').exists()
groups.append('no_official_IO_no_outer_labels_no_root_actual_authorization')
report=dict(status='SOURCE_SYNTHETIC_STDLIB_CONTRACTS_PASS',groups=groups,count=len(groups),synthetic_fit_calls=2,synthetic_optimizer_updates=52,synthetic_training_vjps=104,official_fit_calls=0,official_target_decodes=0,official_models_loaded=0,actual_child_processes=0,actual_fresh_cold_checks=0,outer_scored=False,official_metrics_computed=False,torch_native_threads=1,torch_interop_threads=1,source_hashes={str(p.relative_to(P)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in [P/'source.py',P/'gradient_rule.py',P/'gradient_torch.py',P/'main.py',P/'adapter/main.py']},limitations=['Finite generated toy equations and integration only; no real benefit or actual resource lifecycle established.','Raw split-gradient sum agrees within statedfloat tolerance, not guaranteed bit-identical to prior full-loss backward.','Inprocess toy reload is not actual fresh-child cold validation.'])
(P/'GENERATED_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report))
