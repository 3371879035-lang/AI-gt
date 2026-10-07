"""Generated graph/adapter contracts; no actual data/weights/teacher or training launch."""
import os,sys,ctypes,pathlib,time,json,hashlib,importlib.util,ast,uuid
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
O=pathlib.Path(__file__).resolve().parent;H=O/'adapter';R=O.parents[1]
def load(path,name):
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def free():
 class S(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extra')]
 s=S();s.length=ctypes.sizeof(s);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
import psutil
logical=os.cpu_count();busy=psutil.cpu_percent(interval=.2)/100*logical;ram=free();admission=dict(free_gib=ram,busy_cores=busy,logical=logical,cap=min(20,logical-2),additional=1,native1=True)
if ram<5.9 or busy+1>admission['cap']:
 (O/'GENERATED_CONTRACTS.json').write_text(json.dumps(dict(status='DEFERRED_PREIMPORT',admission=admission,actual_fits=0),indent=2));print('DEFERRED_PREIMPORT');raise SystemExit(0)
m=load(H/'main.py','generated_physical_companion');run=load(H/'run.py','helper_source_only');torch=m.torch;np=m.np
base=load(O.parent/'frozen_latent_pool_4625761bb856/source.py','base_pool_graph_source_only');checks=[]
def check(n,c):
 if free()<5:raise MemoryError('Own generated runtime5GiB')
 if not bool(c):raise AssertionError(n)
 checks.append(n)
torch.manual_seed(2026100307);det=m.g.PhysicalCompanionNet(4,48,4,False).double()
torch.manual_seed(2026100307);shared=m.g.PhysicalCompanionNet(4,48,4,True).double()
torch.manual_seed(2026100307);original=base.AggregationOrderNet(4,48,4,True).double()
check('same_all_initial_parameters',all(torch.equal(v,shared.state_dict()[k]) for k,v in det.state_dict().items()))
check('original_pooled_shared_init',all(torch.equal(v,det.state_dict()[k]) for k,v in original.state_dict().items()))
check('same_stored_and_trainable_capacity',sum(p.numel() for p in det.parameters())==sum(p.numel() for p in shared.parameters()) and all(p.requires_grad for p in det.parameters()))
gen=torch.Generator().manual_seed(828);x=torch.randn(7,4,generator=gen,dtype=torch.float64);q=torch.randn(2,4,generator=gen,dtype=torch.float64);labels=torch.randn(7,1,generator=gen,dtype=torch.float64);mask=torch.zeros(2,7,dtype=torch.bool);mask[:,0]=True
pd,ad,td=det(q,x,labels,mask,return_trace=True,return_aux=True);ps,aa,ts=shared(q,x,labels,mask,return_trace=True,return_aux=True)
check('exact_initial_primary_parent_correction_zero',torch.equal(pd,torch.zeros_like(pd)) and torch.equal(pd,ps))
check('exact_initial_auxiliary_value_equal',torch.equal(ad,aa))
check('exact_original_pool_function',torch.equal(det(q,x,labels,mask),original(q,x,labels,mask)))
check('default_served_return_Tensor',isinstance(det(q,x,labels,mask),torch.Tensor))
truth=torch.tensor([135.,132.],dtype=torch.float64);parent=torch.tensor([126.,121.],dtype=torch.float64)
ld=m.g.physical_losses(pd,ad,truth,parent,125.,27.,125.);ls=m.g.physical_losses(ps,aa,truth,parent,125.,27.,125.)
check('same_initial_primary_and_auxiliary_objective',all(torch.equal(a,b) for a,b in zip(ld,ls)))
for name,net,losses in [('detached',det,ld),('shared',shared,ls)]:
 parameters=[p for n,p in net.named_parameters() if n.split('.')[0] in ('encoder','key','label','transfer')]
 gp=torch.autograd.grad(losses[0],parameters,retain_graph=True,allow_unused=True);ga=torch.autograd.grad(losses[1],parameters,retain_graph=True,allow_unused=True)
 primary=sum(float(v.abs().sum()) for v in gp if v is not None);aux=sum(float(v.abs().sum()) for v in ga if v is not None)
 check(name+'_primary_upstream_zero_at_zerohead',primary==0.)
 check(name+'_auxiliary_shared_gradient_route',aux>1e-12 if name=='shared' else aux==0.)
 net.zero_grad();sum(losses).backward();check(name+'_companion_head_is_trained',net.companion.weight.grad.abs().max()>0)
check('self_exclusion_indices',not (ts['indices']==0).any())
labels2=labels.clone();labels2[0]=800.;p2,a2=shared(q,x,labels2,mask,return_aux=True)
check('fixed_excluded_support_label_auxiliary_zero_dependency',torch.equal(aa,a2))
labels_grad=labels.clone().requires_grad_(True);_,v=shared(q,x,labels_grad,mask,return_aux=True);v.sum().backward();check('excluded_support_label_gradient_zero',torch.equal(labels_grad.grad[0],torch.zeros_like(labels_grad.grad[0])))
# Companion is unused during inference; changed weights/gradient flag cannot change serving.
with torch.no_grad():shared.decoder[-1].weight.fill_(.03)
before=shared(q,x,labels,mask);saved=shared.companion.weight.detach().clone()
with torch.no_grad():shared.companion.weight.fill_(900.)
shared.auxiliary_shared_gradient=False;after=shared(q,x,labels,mask)
check('auxiliary_weights_and_detach_flag_no_serving_effect',torch.equal(before,after))
with torch.no_grad():shared.companion.weight.copy_(saved)
shared.auxiliary_shared_gradient=True
fd=[]
for name,idx in [('encoder.0.weight',(0,0)),('key.weight',(0,0)),('label.weight',(0,0)),('transfer.0.weight',(0,0)),('companion.weight',(0,0))]:
 p=dict(shared.named_parameters())[name];shared.zero_grad();pr,aux=shared(q,x,labels,mask,return_aux=True);loss=m.g.physical_losses(pr,aux,truth,parent,125.,27.,125.)[1];loss.backward();analytic=float(p.grad[idx]);original_value=float(p[idx].detach());h=1e-5;vals=[];ids=[]
 for sign in [1,-1]:
  with torch.no_grad():p[idx]=original_value+sign*h
  pr,aux,t=shared(q,x,labels,mask,return_aux=True,return_trace=True);vals.append(float(m.g.physical_losses(pr,aux,truth,parent,125.,27.,125.)[1].detach()));ids.append(t['indices'])
 with torch.no_grad():p[idx]=original_value
 numerical=(vals[0]-vals[1])/(2*h);error=abs(analytic-numerical);check('active_aux_FD_'+name,error<2e-8+2e-5*abs(analytic) and torch.equal(ids[0],ids[1]) and torch.equal(ids[0],ts['indices']));fd.append(dict(parameter=name,analytic=analytic,numerical=numerical,error=error,topk_unchanged=True))
# Two finite generated adapter calls, no selection labels, no serialized model loading.
rng=np.random.default_rng(903);raw=rng.normal(size=(24,22));raw[:,21]=rng.integers(0,3,24);names=['f'+str(i) for i in range(21)]+['spout_no'];targets=np.c_[100+raw[:,0],125+3*raw[:,1]+raw[:,2]**2];parents=np.c_[np.full(24,100.),np.full(24,125.)];results={}
for arm in ('detached_companion','shared_companion'):
 config={'arm':arm};setting={**m.DEFAULTS,'arm':arm,'epochs':2};v=m.fit_predict(config,raw[:16],targets[:16],parents[:16],raw[16:20],parents[16:20],names,2026100307,selected_settings=setting);results[arm]=v
 check(arm+'_two_epochs_two_updates',v['diagnostics']['actual_passes']==2 and v['diagnostics']['optimizer_updates']==2)
 check(arm+'_companion_gradient_metric',v['diagnostics']['gradient_route_first_minibatch'][0]['companion_shared_L2']>0 if arm=='shared_companion' else all(r['companion_shared_L2']==0 for r in v['diagnostics']['gradient_route_first_minibatch']))
 check(arm+'_first_primary_gradient_zero',v['diagnostics']['gradient_route_first_minibatch'][0]['primary_shared_L2']==0)
 check(arm+'_extra_VJP_accounting',v['diagnostics']['extra_gradient_probe_vjps']==4)
 check(arm+'_ownfit_rebuild_and_Iron_copy',v['model'].prep.fingerprint()==m.Prep(raw[:16],names).fingerprint() and np.array_equal(v['prediction'][:,0],parents[16:20,0]))
 c=m.validated_config(json.loads(json.dumps(v['model'].c)));n=m.g.PhysicalCompanionNet(4,c['width'],c['neighbors'],c['arm']=='shared_companion');check(arm+'_serialized_arm_semantics',n.auxiliary_shared_gradient==(arm=='shared_companion'))
check('generated_adapter_initial_parameters_same',results['detached_companion']['diagnostics']['initial_parameter_sha256']==results['shared_companion']['diagnostics']['initial_parameter_sha256'])
check('generated_adapter_shuffle_same',results['detached_companion']['diagnostics']['permutation_hashes']==results['shared_companion']['diagnostics']['permutation_hashes'])
check('gradient_route_changes_shared_trajectory',m.digest(results['detached_companion']['model'].net)!=m.digest(results['shared_companion']['model'].net))
worker=load(R/'worker_template.py','original_worker_learning_only');indices=dict(selection_train_idx=np.arange(16),selection_valid_idx=np.arange(16,20),train_idx=np.arange(20),valid_idx=np.arange(20,24));pp={k:parents[sl] for k,sl in [('selection_train_oof',slice(16)),('selection_valid_pred',slice(16,20)),('train_oof',slice(20)),('valid_pred',slice(20,24))]};yy=targets.copy();yy[20:]=np.nan;calls=[]
class Spy:
 @staticmethod
 def fit_predict(config,x,y,p,q,qp,names,seed,**kw):calls.append(dict(fit=len(x),query=len(q),targets_finite=bool(np.isfinite(y).all()),selection='selection_y' in kw,refit='selected_settings' in kw));return dict(selected_settings={'epochs':0})
worker.learning_calls(Spy,{'arm':'shared_companion'},raw,yy,pp,names,indices,2026100307)
check('original_worker_two_legal_calls',calls==[dict(fit=16,query=4,targets_finite=True,selection=True,refit=False),dict(fit=20,query=4,targets_finite=True,selection=False,refit=True)] and np.isnan(yy[20:]).all())
try:run.gate();rejected=False
except (ValueError,RuntimeError):rejected=True
check('missing_root_actual_gate_rejected',rejected)
private=H/'GENERATED_PRIVATE'/uuid.uuid4().hex;private.mkdir(parents=True);run.write(private/'JSON.json',dict(f=np.float32(.1),b=np.bool_(True),i=np.int64(3)));check('NPscalar_JSONsafe',json.loads((private/'JSON.json').read_text())==dict(f=float(np.float32(.1)),b=True,i=3))
static_source=(H/'run.py').read_text();static={'parallel_fit_mode_only':"str(H/'run.py'),'--fit-arm',arm" in static_source,'persist_before_fit_only_exit':static_source.index("write(directory/'FIT_COMPLETE.json'")<static_source.index("if not finalize_cold:"),'cold_after_fit_children_exit':static_source.index('if not pending and len(results)==2')>static_source.index('if code is not None:'),'cold_zero_fit_mode':"str(H/'run.py'),'--resume-cold',arm" in static_source,'exact_identity_mutex_receipts':all(n in static_source for n in ['create_time','cmdline','argv','held_execution.close()','attempt_id','output_sha256']),'selective_labels_only':"selective_targets(R/'data/dataset.npz',len(x),tr.tolist())" in static_source and "np.isnan(y[va]).all()" in static_source,'finite_720_23040':'>720' in static_source and '>23040' in static_source,'duplicate_STOP':"Existing arm record; automatic fit retry prohibited" in static_source and 'Owned STOP before admission' in static_source}
for k,v in static.items():check('static_'+k,v)
report=dict(status='GENERATED_PHYSICAL_COMPANION_CONTRACTS_PASS',count=len(checks),checks=checks,admission=admission,runtime_free_gib=free(),fd=fd,stored_parameter_count=sum(p.numel() for p in det.parameters()),companion_parameters=sum(p.numel() for p in det.companion.parameters()),generated_training_calls=2,generated_optimizer_updates=4,generated_extra_diagnostic_VJPs=8,actual_official_fits=0,official_target_decodes=0,checkpoint_loads=0,training_launches=0,source_sha256=hashlib.sha256((O/'source.py').read_bytes()).hexdigest(),source_files={n:hashlib.sha256((H/n).read_bytes()).hexdigest() for n in ['main.py','run.py','resource_guard.py','cold_attempts.py','execution_mutex.py']},remaining='Actual original-worker selection/ownrefit cold and deployment benefit untested; no rootgate',no_gain_claim=True)
(O/'GENERATED_CONTRACTS.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(H/'GENERATED_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(H/'ENGINEERING_SOURCE_REPORT.json').write_text(json.dumps(dict(status='SOURCE_AND_GENERATED_ENGINEERING_ONLY',static=static,source_files=report['source_files'],current_actual_fits=0,remaining_actual_checks=['root independent source gate','actual auxiliary gradient/primary conflict trajectories','actual ownfit prep/support/refit and main-inner-only selection','actual selected/terminal/refit same+freshcold child receipts','actual resource budget and sequential cold completion']),indent=2),encoding='utf-8')
print(json.dumps(dict(status=report['status'],count=len(checks),actual_fits=0,generated_training_calls=2)))
