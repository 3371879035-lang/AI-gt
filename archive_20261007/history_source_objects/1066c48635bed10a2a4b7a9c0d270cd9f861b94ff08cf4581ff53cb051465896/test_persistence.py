"""Injected actual helper functions/classes; stdlib IO only, no numeric import."""
import ast,pathlib,json,hashlib,tempfile,types,sys,math,struct,time,uuid,traceback,importlib.util
H=pathlib.Path(__file__).resolve().parent
names={'json_scalar','write','write_failure_preserved','record_failure','epoch0_aggregation_compatibility','validate_stage_result','persist_stage','qualify_persisted_stage','verify_persisted','StagePersistProxy','gate','require_own_fit_exit_before_cold','resume_cold'}
ns=dict(pathlib=pathlib,json=json,hashlib=hashlib,sys=sys,math=math,struct=struct,time=time,uuid=uuid,traceback=traceback,__file__=str(H/'run.py'))
ns['os']=__import__('os');ns['sha']=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
nodes=[n for n in ast.parse((H/'run.py').read_text('utf-8')).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),'<injected actual runtime functions>','exec'),ns);groups=[]
class Deferred(RuntimeError):pass
ns['resources']=types.SimpleNamespace(ResourceDeferred=Deferred)
ns['identity']=lambda:dict(pid=1,create_time=10.,executable='D:/python/python.exe',cmdline=['fake_parent'])
class Vector(list):
 def __sub__(self,other):return Vector(a-b for a,b in zip(self,other))
 def mean(self):return sum(self)/len(self)
 def max(self):return max(self)
class Matrix(list):
 def __getitem__(self,key):
  if isinstance(key,tuple):return Vector(row[key[1]] for row in list.__getitem__(self,key[0]))
  return list.__getitem__(self,key)
class FakeNP:
 @staticmethod
 def abs(v):return Vector(abs(x) for x in v)
 @staticmethod
 def savez(path,**kw):pathlib.Path(path).write_text(json.dumps(kw),'utf-8')
 @staticmethod
 def save(path,value):pathlib.Path(path).write_text(json.dumps(value),'utf-8')
class FakeModel:
 def __init__(self,arm):self.c={'arm':arm};self.epoch=26
 def save(self,path):pathlib.Path(path).write_text('fake_model_'+self.c['arm'],'utf-8')
 def predict(self,x,parent):return parent
class FakeModule:
 np=FakeNP
 def __init__(self,arm='raw_shared'):self.arm=arm;self.calls=0;self.fail_refit=False
 def fit_predict(self,*args,**kw):
  self.calls+=1;stage='selection' if kw.get('selection_y') is not None else 'refit'
  if self.fail_refit and stage=='refit':raise RuntimeError('injected refit failure')
  steps=234 if stage=='selection' else 286
  d=dict(actual_passes=26,optimizer_updates=steps,training_loss_vjps=2*steps,extra_gradient_probe_vjps=0,gradient_policy='metabalance_per_shared_tensor_EMA' if self.arm=='metabalance_shared' else 'raw_shared_sum',auxiliary_shared_gradient=True,auxiliary_served=False,query_labels_in_gradient=False,gradient_ema_beta=.9,gradient_relax=.7,gradient_composition_per_update=[dict(update=i+1,training_vjps=2,extra_diagnostic_vjps=0) for i in range(steps)])
  row=dict(epoch=0)
  if stage=='selection':row['selection_time_mae_min']=1.
  return dict(model=FakeModel(self.arm),terminal_model=FakeModel(self.arm),selected_settings=dict(arm=self.arm,epochs=26),curves=[row,dict(epoch=26)],diagnostics=d)
ns['fixed_probe_diagnostics']=lambda *a:dict(injected_fixed_no_target_probe=True,new_fit_calls=0)
args=(dict(arm='raw_shared'),Matrix([[1.]]),Matrix([[1.,2.]]),Matrix([[1.,3.]]),Matrix([[1.]]),Matrix([[1.,3.]]),['fake_field'],2026100307)
class Guard:
 def admission(self,*a,**kw):pass
 def report(self):return {'injected':True}
# First successful stage persists even when second learner raises.
with tempfile.TemporaryDirectory(dir=H) as temp:
 directory=pathlib.Path(temp);state=dict(phase='input',completed_stages=[]);m=FakeModule();proxy=ns['StagePersistProxy'](m,directory,state)
 proxy.fit_predict(*args,selection_y=Matrix([[1.,2.]]));m.fail_refit=True
 try:proxy.fit_predict(*args,selected_settings={'arm':'raw_shared','epochs':26})
 except RuntimeError as error:ns['record_failure'](directory,state,Guard(),error)
 else:raise AssertionError('Injected failure')
 assert state['completed_stages']==['selection'] and (directory/'selection_PERSISTED.json').exists()
 assert not (directory/'refit_PERSISTED.json').exists();assert json.loads((directory/'FAILURE.json').read_text())['phase']=='refit'
 try:ns['verify_persisted'](directory)
 except ValueError:pass
 else:raise AssertionError('Missing refit invented')
 groups.append('partial_selection_persist_retained_refit_failure_no_missing_state_invented')
# Real helper serializer/receipt verifier with fake model and NP IO.
with tempfile.TemporaryDirectory(dir=H) as temp:
 directory=pathlib.Path(temp);state=dict(phase='input',completed_stages=[]);m=FakeModule();proxy=ns['StagePersistProxy'](m,directory,state)
 proxy.fit_predict(*args,selection_y=Matrix([[1.,2.]]));proxy.fit_predict(*args,selected_settings={'arm':'raw_shared','epochs':26})
 assert state['completed_stages']==['selection','refit'] and ns['verify_persisted'](directory)
 for label in ('selected','selection_terminal','refit','refit_terminal'):
  assert (directory/(label+'.pt')).exists();assert set(json.loads((directory/(label+'_INPUT.npz')).read_text()))=={'X','parent'}
 (directory/'selected.pt').write_bytes(b'corrupted_fake_state')
 try:ns['verify_persisted'](directory)
 except ValueError:pass
 else:raise AssertionError('Hash corruption')
 groups.append('four_fake_states_targetfree_inputs_stage_receipts_hash_corruption_rejected')
# Returned but invalid stage data must still persist for debug, never qualify.
for issue in ('budget','aggregate'):
 with tempfile.TemporaryDirectory(dir=H) as temp:
  directory=pathlib.Path(temp);state=dict(phase='input',completed_stages=[]);m=FakeModule();original=m.fit_predict
  def bad_return(*a,**kw):
   result=original(*a,**kw)
   if issue=='budget':result['diagnostics']['optimizer_updates']=17
   else:result['curves'][0]['selection_time_mae_min']=100.
   return result
  m.fit_predict=bad_return;proxy=ns['StagePersistProxy'](m,directory,state)
  try:proxy.fit_predict(*args,selection_y=Matrix([[1.,2.]]))
  except ValueError as error:ns['record_failure'](directory,state,Guard(),error)
  else:raise AssertionError('Invalid return accepted')
  assert state['completed_stages']==['selection'] and state.get('validated_stages',[])==[]
  for label in ('selected','selection_terminal'):
   assert all((directory/(label+suffix)).exists() for suffix in ('.pt','_INPUT.npz','_EXPECTED.npy'))
  receipt=json.loads((directory/'selection_PERSISTED.json').read_text());assert receipt['result_validation']=='PENDING' and receipt['status']=='RETURNED_STAGE_PERSISTED_VALIDATION_PENDING'
  assert (directory/'selection_DIAGNOSTICS_RETURNED.json').exists() and (directory/'selection_CURVES_RETURNED.json').exists()
  try:ns['verify_persisted'](directory)
  except ValueError:pass
  else:raise AssertionError('Unqualified returned state eligible for cold')
  groups.append('invalid_return_'+issue+'_models_and_raw_metadata_persist_before_failure_unqualified')

# New diagnostics count actual training VJPs instead of legacy probes.
m=FakeModule('metabalance_shared');result=m.fit_predict(*args,selection_y=Matrix([[1.,2.]]));assert ns['validate_stage_result'](result,'selection','metabalance_shared')
result['diagnostics']['training_loss_vjps']=52
try:ns['validate_stage_result'](result,'selection','metabalance_shared')
except ValueError:pass
else:raise AssertionError('Legacy probe52 used as training count')
groups.append('actual_new_gradient_schema_requires468selectionVJP_not_legacy52')
a=1.;b=math.nextafter(a,2.);compat=ns['epoch0_aggregation_compatibility'](a,b,20.);assert compat['bitwise_equal'] is False and compat['abs_error_min']>0
try:ns['epoch0_aggregation_compatibility'](1.,1.001,20.)
except ValueError:pass
else:raise AssertionError('Out of bound aggregation')
groups.append('python_sum_numpy_mean_predeclared32float64eps_error_and_bitwise_report')
with tempfile.TemporaryDirectory(dir=H) as temp:
 root=pathlib.Path(temp);ns['H']=root/'runtime';ns['H'].mkdir();ns['R']=root
 try:ns['gate']()
 except ValueError:pass
 else:raise AssertionError('No runtime gate')
 groups.append('absent_runtime_ROOT_GATE_fails_before_numeric_or_target_access')
# Own all-fit-exit check covers manual cold, other arm, and launch-to-START gap.
spec=importlib.util.spec_from_file_location('_fake_identity_utility',H/'cold_attempts.py');attempts=importlib.util.module_from_spec(spec);spec.loader.exec_module(attempts)
with tempfile.TemporaryDirectory(dir=H) as temp:
 root=pathlib.Path(temp);ns['H']=root/'runtime';ns['H'].mkdir();ns['R']=root;ns['attempts']=attempts
 identity=dict(pid=8,create_time=100.,executable='D:/python/python.exe',cmdline=['--fit-arm','metabalance_shared']);procs={8:identity};ns['process_lookup']=lambda pid:procs.get(pid)
 start=ns['H']/'PRIVATE/metabalance_shared/START.json';start.parent.mkdir(parents=True);start.write_text(json.dumps(identity),'utf-8')
 try:ns['require_own_fit_exit_before_cold']()
 except RuntimeError:pass
 else:raise AssertionError('Live other arm allowed cold')
 procs.clear();assert ns['require_own_fit_exit_before_cold']()
 ledger=root/'OWNED_START_RESERVATIONS/LEDGER.json';ledger.parent.mkdir();ledger.write_text(json.dumps({'entries':[dict(helper_sha256=ns['sha'](H/'run.py'),cmdline=['--fit-arm','raw_shared'],state='RESERVED')]}),'utf-8')
 try:ns['require_own_fit_exit_before_cold']()
 except RuntimeError:pass
 else:raise AssertionError('Uncertain launch gap allowed cold')
 groups.append('manual_cold_rejects_live_other_arm_and_uncertain_launch_gap')
# Parent finalizers must acquire global finite lock before heavy import and
# release it on injected load failure. No real kernel/process/numeric IO.
with tempfile.TemporaryDirectory(dir=H) as temp:
 root=pathlib.Path(temp);ns['H']=root;directory=root/'PRIVATE/raw_shared';directory.mkdir(parents=True)
 (directory/'FIT_COMPLETE.json').write_text('{}','utf-8');(directory/'START.json').write_text(json.dumps(identity),'utf-8');events=[]
 ns['gate']=lambda:None;ns['require_own_fit_exit_before_cold']=lambda:True;ns['new_guard']=Guard;ns['verify_persisted']=lambda d:True;ns['process_lookup']=lambda pid:None
 class FakeAttempts:
  inspect_identity=staticmethod(lambda old,lookup:{'exited':True})
  @staticmethod
  def acquire_lock(home,*a):events.append('lock:'+pathlib.Path(home).name);return str(home)
  @staticmethod
  def release_lock(home,token):events.append('release:'+pathlib.Path(home).name)
 class Busy(RuntimeError):pass
 class Handle:
  def close(self):events.append('kernel_preflight_closed')
 ns['attempts']=FakeAttempts;ns['execution']=types.SimpleNamespace(ExecutionBusy=Busy,acquire=lambda h:Handle())
 def no_import(*a):events.append('would_import_numeric');raise RuntimeError('injected module failure')
 ns['load']=no_import;ns['P']=root;ns['record_failure']=lambda *a:events.append('failure_preserved')
 try:ns['resume_cold']('raw_shared')
 except RuntimeError:pass
 else:raise AssertionError('Expected injected load failure')
 assert events[:4]==['lock:COLD_FINALIZATION','kernel_preflight_closed','lock:raw_shared','would_import_numeric'] and events[-2:]==['release:raw_shared','release:COLD_FINALIZATION']
 groups.append('global_parent_finalizer_lock_before_import_release_on_failure_zero_fit')
report=dict(status='INJECTED_PERSISTENCE_AND_INTERFACE_CONTRACTS_PASS',groups=groups,count=len(groups),numeric_imports=0,real_models_loaded=0,target_decodes=0,official_fits=0,actual_process_launches=0,actual_fresh_cold_checks=0,helper_sha256=hashlib.sha256((H/'run.py').read_bytes()).hexdigest(),scope='AST-extracted actual finite helper functions with fake model/NP IO, injected identities and locks. Does not establish real Windows lock or numerical cold behavior.')
(H/'PERSISTENCE_CONTRACT_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report))
