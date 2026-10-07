"""AST-isolated execution contracts. No model/runtime/data imports or fits."""
from pathlib import Path
import ast,json,hashlib,types,time
HERE=Path(__file__).resolve().parent;HELPER=HERE/'actual_engineering/run.py'
tree=ast.parse(HELPER.read_text('utf-8'));text=HELPER.read_text('utf-8');checks={}
names=('resource_plan','exclusive_marker','stage_budget','cpu_admission')
functions=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name in names]
fixture=HERE/'SYNTHETIC_EXECUTION_FIXTURE';fixture.mkdir(exist_ok=True)
space=dict(json=json,pathlib=__import__('pathlib'),time=time,ROOT=fixture/'root',SOURCE=fixture/'source',HERE=fixture/'engineering')
for key in ('ROOT','SOURCE','HERE'):space[key].mkdir(exist_ok=True)
captured=[];space['write']=lambda name,value:captured.append((name,value));space['free']=lambda:6.0
exec(compile(ast.Module(body=functions,type_ignores=[]),str(HELPER),'exec'),space)
plan=space['resource_plan']
checks['22core_cap20_reserve2']=plan(22,80.,6.)['core_cap']==20
checks['larger_host_still_cap20']=plan(32,50.,6.)['core_cap']==20
checks['smaller_host_reserves2']=plan(8,50.,6.)['core_cap']==6
for label,args in [('busy20plusnew',(22,91.,6.)),('RAMpreimport',(22,0.,5.89)),('busy100',(22,100.,6.)),('unsupportedparallel',(22,0.,6.,2))]:
 try:plan(*args);checks[label+'_fail_closed']=False
 except (RuntimeError,ValueError):checks[label+'_fail_closed']=True
checks['exact5point9_allowed']=plan(22,0.,5.9)['available_gib']==5.9
marker=fixture/('START_'+str(time.time_ns())+'.json');identity=dict(pid=123,process_create_time=321.,executable='generated',command=['generated'],helper_sha256='fixture',module_sha256='fixture',seed=2026100301)
space['exclusive_marker'](marker,identity);before=marker.read_bytes()
try:space['exclusive_marker'](marker,dict(pid=999));checks['duplicate_exclusive_START_rejected']=False
except FileExistsError:checks['duplicate_exclusive_START_rejected']=True
checks['original_marker_preserved']=marker.read_bytes()==before and json.loads(before)==identity
checks['stage_count_advances']=space['stage_budget']({},'selection',0)==1
for label,args in [('repeatphase',({'selection':{}},'selection',1)),('fifthfit',({},'selection',4)),('invalidphase',({},'other',0))]:
 try:space['stage_budget'](*args);checks[label+'_rejected']=False
 except ValueError:checks[label+'_rejected']=True
class FakeCPU:
 def cpu_count(self,logical):return 22
 def cpu_percent(self,interval):return 10.
record=space['cpu_admission']('fixture',FakeCPU());checks['CPUadmission_records_policy']=record['new_native_workers']==1 and captured[-1][0]=='fixture_ADMISSION.json'
for key in ('ROOT','SOURCE','HERE'):
 stop=space[key]/'STOP';stop.write_text('generated STOP')
 try:space['cpu_admission']('fixture',FakeCPU());checks[key+'_STOP_failclosed']=False
 except RuntimeError:checks[key+'_STOP_failclosed']=True
 stop.unlink()
main=next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='main');lines={}
for node in ast.walk(main):
 if isinstance(node,ast.Import):
  for alias in node.names:lines[alias.name]=node.lineno
checks['input_hash_loop_before_numpy_import']=text.index("for p,h in bindings.items():")<text.index('import numpy as np,torch')
checks['CPU_START_before_numerical_import']=text.index("if not cold:exclusive_marker(HERE/'START.json',identity)")<text.index('import numpy as np,torch')
checks['identity_complete']=all(k in text for k in ('process_create_time','executable=me.exe()','command=me.cmdline()','helper_sha256=sha','module_sha256=MODULE_HASH'))
checks['exclusive_arm_and_stage_markers']="exclusive_marker(folder/'START.json'" in text and "phase+'_START.json'" in text
checks['each_stage_admitted']="cpu_admission(arm+'_'+phase,psutil)" in text
checks['fresh_child_and_cold_entry_admitted']="cpu_admission(arm+'_fresh_child',psutil)" in text and "('fresh_'+sys.argv[2]) if cold" in text
checks['selected_terminal_scope_explicit']="terminal_selection_weights_retained=False" in text and 'does not prove terminal exchange activation' in text
checks['no_synthetic_numerical_import']=not any(isinstance(v,ast.Import) and any(a.name in ('numpy','torch','psutil') for a in v.names) for v in ast.walk(ast.parse(Path(__file__).read_text('utf-8'))))
report=dict(status='PASS' if all(checks.values()) else 'FAIL',contracts=len(checks),checks=checks,helper_sha256=hashlib.sha256(HELPER.read_bytes()).hexdigest(),model_sha256=hashlib.sha256((HERE/'cross_target_exchange.py').read_bytes()).hexdigest(),actual_fit_calls=0,official_data_or_weights_loaded=False,numerical_runtime_imported=False,CPU_samples_are_generated=True)
(HERE/'EXECUTION_CONTRACT_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report));assert all(checks.values())
