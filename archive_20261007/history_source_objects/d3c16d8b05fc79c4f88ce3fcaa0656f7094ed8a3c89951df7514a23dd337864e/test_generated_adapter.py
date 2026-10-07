"""Owned generated adapter replay; no real inputs, serialized checkpoints or child launches."""
import os,sys,ctypes,json,time,hashlib,importlib.util,pathlib,uuid,ast
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
H=pathlib.Path(__file__).resolve().parent;O=H.parent;R=O.parents[1]
def load(path,name):
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def free():
 class S(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extra')]
 s=S();s.length=ctypes.sizeof(s);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
import psutil
logical=os.cpu_count();busy=psutil.cpu_percent(interval=.2)/100*logical;ram=free();cap=min(20,logical-2)
admission=dict(preimport_free_gib=ram,busy_cores=busy,additional=1,logical=logical,cap=cap,native=1)
if ram<5.9 or busy+1>cap:
 (H/'GENERATED_REPLAY_REPORT.json').write_text(json.dumps(dict(status='DEFERRED_BEFORE_NUMERICAL_IMPORT',admission=admission,actual_fits=0,synthetic_training_calls=0),indent=2));print('DEFERRED before numeric import');raise SystemExit(0)
main=load(H/'main.py','owned_generated_adapter');old=load(O.parent/'frozen_latent_pool_4625761bb856/adapter/main.py','original_generated_reference');run=load(H/'run.py','owned_helper_source');worker=load(R/'worker_template.py','original_learning_calls_only')
np=main.np;torch=main.torch;checks=[]
def check(n,c):
 if free()<5:raise MemoryError('Generated runtime5GiB')
 if not bool(c):raise AssertionError(n)
 checks.append(n)
rng=np.random.default_rng(88401);x=rng.normal(size=(24,22));x[:,21]=rng.integers(0,3,len(x));names=['f'+str(i) for i in range(21)]+['spout_no'];y=np.c_[100+2*x[:,0],125+3*x[:,1]+x[:,2]**2];parent=np.c_[np.full(24,100.),np.full(24,125.)]
fit=16;q=x[16:20];qp=parent[16:20];settings={**main.DEFAULTS,'arm':'masked_cross_moment','epochs':2};oldsettings={**old.DEFAULTS,'arm':'pool_then_decode','epochs':2}
# Two bounded generated own-refit calls; no selection-label metric or sweep.
a=main.fit_predict({'arm':'masked_cross_moment'},x[:fit],y[:fit],parent[:fit],q,qp,names,2026100307,selected_settings=settings)
b=old.fit_predict({'arm':'pool_then_decode'},x[:fit],y[:fit],parent[:fit],q,qp,names,2026100307,selected_settings=oldsettings)
shared_exact=all(torch.equal(v,a['model'].net.state_dict()[k]) for k,v in b['model'].net.state_dict().items());prediction_exact=np.array_equal(a['prediction'],b['prediction']);curves_exact=a['curves']==b['curves']
check('original_control_initial_shared_state_preserved',all(k in a['model'].net.state_dict() for k in b['model'].net.state_dict()))
# Observed fixture comparison, not an assertion about arbitrary historical full training.
comparison=dict(shared_terminal_bitwise=shared_exact,prediction_bitwise=prediction_exact,curves_exact=curves_exact,fixture_epochs=2,fixture_rows=16,scope='This generated fixture only; extra zero gate participates in clipnorm, no promise old full-training replay')
check('same_generated_shuffle_prefix',a['diagnostics']['permutation_hashes']==b['diagnostics']['permutation_hashes'])
check('default_predict_matrix',a['prediction'].shape==(4,2))
check('graph_default_return_tensor',isinstance(a['model'].net(torch.from_numpy(a['model'].memory[:2]),torch.from_numpy(a['model'].memory),torch.from_numpy(a['model'].labels)),torch.Tensor))
check('masked_gate_parameter_zero',torch.equal(a['model'].net.cross_gate,torch.zeros_like(a['model'].net.cross_gate)))
check('masked_gate_gradient_report_zero',a['diagnostics']['cross_gate_max_abs_gradient']==0.)
check('masked_gate_motion_report_zero',a['diagnostics']['cross_gate_terminal_max_abs_motion']==0.)
check('generated_two_epoch_updates_correct',a['diagnostics']['optimizer_updates']==2 and b['diagnostics']['optimizer_updates']==2)
check('own_fit_prep',a['model'].prep.fingerprint()==main.Prep(x[:16],names).fingerprint())
check('own_fit_normalizer',a['model'].center==float(np.median(y[:16,1])) and a['model'].scale==float(y[:16,1].std()))
check('parent_Iron_copy',np.array_equal(a['prediction'][:,0],qp[:,0]))
for arm in ('masked_cross_moment','active_cross_moment'):
 c=main.validated_config(json.loads(json.dumps({**main.DEFAULTS,'arm':arm})))
 net=main.g.CrossMomentNet(4,c['width'],c['neighbors'],c['arm']=='active_cross_moment')
 check(arm+'_serialized_config_semantics',net.cross_moment_active==(arm=='active_cross_moment'))
for bad in [{'arm':'pool_then_decode'},{'width':49},{'extra':1}]:
 try:main.validated_config({**main.DEFAULTS,**bad});rejected=False
 except ValueError:rejected=True
 check('reject_config_'+str(bad),rejected)
indices=dict(selection_train_idx=np.arange(16),selection_valid_idx=np.arange(16,20),train_idx=np.arange(20),valid_idx=np.arange(20,24));parents={k:parent[sl] for k,sl in [('selection_train_oof',slice(0,16)),('selection_valid_pred',slice(16,20)),('train_oof',slice(0,20)),('valid_pred',slice(20,24))]};labels=y.copy();labels[20:]=np.nan;calls=[]
class Spy:
 @staticmethod
 def fit_predict(config,fx,fy,pa,qx,pq,names,seed,**kw):
  calls.append(dict(fit_rows=len(fx),query_rows=len(qx),fit_finite=bool(np.isfinite(fy).all()),selection='selection_y' in kw,ownrefit='selected_settings' in kw,seed=seed));return dict(selected_settings=dict(epochs=0))
worker.learning_calls(Spy,{'arm':'active_cross_moment'},x,labels,parents,names,indices,2026100307)
check('original_learning_calls_select_then_ownrefit',calls==[dict(fit_rows=16,query_rows=4,fit_finite=True,selection=True,ownrefit=False,seed=2026100307),dict(fit_rows=20,query_rows=4,fit_finite=True,selection=False,ownrefit=True,seed=2026100307)])
check('outer_query_targets_NaN',np.isnan(labels[20:]).all())
root=H/'GENERATED_PRIVATE'/uuid.uuid4().hex;root.mkdir(parents=True)
run.write(root/'SCALARS.json',dict(f32=np.float32(.1),i64=np.int64(2),boolean=np.bool_(True)));j=json.loads((root/'SCALARS.json').read_text());check('numpy_scalar_JSON_safe',j==dict(f32=float(np.float32(.1)),i64=2,boolean=True))
try:run.write(root/'ARRAY_INVALID.json',dict(a=np.zeros(2)));rejected=False
except TypeError:rejected=True
check('JSON_arrays_not_silently_published',rejected)
try:run.gate();rejected=False
except (ValueError,RuntimeError):rejected=True
check('missing_root_gate_failclosed',rejected)
run.exclusive_start(root/'START.json',dict(generated=True))
try:run.exclusive_start(root/'START.json',dict(generated=True));rejected=False
except FileExistsError:rejected=True
check('exclusive_start_duplicate_rejected',rejected)
held=run.execution.acquire(root)
try:
 try:run.execution.acquire(root);rejected=False
 except run.execution.ExecutionBusy:rejected=True
 check('real_same_process_mutex_contention',rejected)
finally:held.close()
again=run.execution.acquire(root);again.close();check('real_same_process_mutex_release',True)
probe=run.fixed_probe_diagnostics(main,a['model'],x[:16]);check('mechanism_specific_probe_names','fixed_zero_gate' in probe and 'fixed_pair_label_association_reverse_permutation' in probe and 'order_swap' not in probe)
check('masked_zero_gate_probe_gap_zero',probe['fixed_zero_gate']['mean_abs_min']==0.)
# Graph activation fixture already has separate FD contract; here ensure adapter probe restores gate/config.
check('probe_restores_gate_and_arm',not a['model'].net.cross_moment_active and torch.equal(a['model'].net.cross_gate,torch.zeros_like(a['model'].net.cross_gate)))
source=(H/'run.py').read_text(); main_source=(H/'main.py').read_text()
static={'gate_before_model_import':source.index('g=gate();guard=new_guard();guard.admission()')<source.index("module=load(H/'main.py','_original_adapter')"),'selective_TR_decoder':"selective_targets(R/'data/dataset.npz',len(x),tr.tolist())" in source,'outer_NaN_assertion':"np.isnan(y[va]).all()" in source,'only_original_learning_calls':"worker.learning_calls(StagePersistProxy" in source and 'worker.run(' not in source,'immediate_stage_persist':source.index('persist_stage(self.module,result')<source.index("self.state['phase']=stage+'_fixed_probe'"),'cold_child_execution_handle_finally':"finally:held_execution.close()" in source,'cold_receipt_identity_hashes':all(k in source for k in ['create_time','executable','cmdline','argv','attempt_id','output_sha256','model_sha256']),'all_four_states_cold_after_fits':"('selected','selection_terminal','refit','refit_terminal')" in source,'pair_caps':'>720' in source and '>23040' in source,'dynamic_second_arm_RAM':"7.5 if running else 5.9" in source,'no_auto_fit_retry':"Existing arm record; automatic fit retry prohibited" in source,'config_load_active_flag':"v['config']['arm']=='active_cross_moment'" in main_source,'private_gate_gradient_motion':all(k in main_source for k in ['cross_gate_max_abs_gradient','cross_gate_terminal_max_abs_motion','gate_tanh_selected'])}
for k,v in static.items():check('static_'+k,v)
# No model/checkpoint save/load or child creation occurs in this generated test.
report=dict(status='GENERATED_REPLAY_AND_ENGINEERING_CONTRACTS_PASS',checks=checks,count=len(checks),admission=admission,runtime_free_gib=free(),comparison_original_control= comparison,generated_training_calls=2,generated_optimizer_updates=4,actual_fit_calls=0,official_target_decodes=0,checkpoint_loads=0,child_launches=0,current_cold_checks_run=False,real_child_mutex_evidence='Historical byte-bound v3 real child receipts; no current child launches. Current same-process kernel lock only tested.',graph_sha256=main.GRAPH_SHA,source_sha256={n:hashlib.sha256((H/n).read_bytes()).hexdigest() for n in ['main.py','run.py','resource_guard.py','cold_attempts.py','execution_mutex.py']},worker_sha256=hashlib.sha256((R/'worker_template.py').read_bytes()).hexdigest(),no_gain_claim=True)
(H/'GENERATED_REPLAY_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(H/'ENGINEERING_SOURCE_REPORT.json').write_text(json.dumps(dict(status='SOURCE_STATIC_AND_GENERATED_ADAPTER_CHECKS_PASS_ACTUAL_GATE_ABSENT',static_assertions=static,source_hashes=report['source_sha256'],current_actual_fits=0,remaining_actual_checks=['root full source/helper review and gate','fit local own-refit reconstruction on actual rows','gate gradient/motion and fixed fit-X association reliance','all selected/terminal/refit actual same+freshcold target-free children with real identity/mutex receipts','full selection/refit curves and total resource sample receipts'],inherited_real_child_evidence='See ANCESTRY_BINDINGS.json; original evidence not reclassified as current actual execution'),indent=2),encoding='utf-8')
print(json.dumps(dict(status=report['status'],count=len(checks),comparison=comparison,actual_fits=0,checkpoint_loads=0,child_launches=0)))
