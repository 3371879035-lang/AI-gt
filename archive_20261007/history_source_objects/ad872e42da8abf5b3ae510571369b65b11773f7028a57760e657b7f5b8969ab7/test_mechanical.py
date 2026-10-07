"""Zero-learner mock/AST contracts. Never imports main/numpy/torch/data."""
import os,sys,pathlib,ast,hashlib,json,importlib.util
sys.dont_write_bytecode=True
H=pathlib.Path(__file__).resolve().parent;P=H.parent;R=P.parents[1]
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
run=load(H/'run.py','_mock_helper');res=run.resources;passed=[]
def check(n,v):
    if not bool(v):raise AssertionError(n)
    passed.append(n)
now=[0.];ram=[8.];busy=[10.];samples=[0]
def cpu():samples[0]+=1;return busy[0]
guard=res.PeriodicGuard(lambda:ram[0],cpu,22,clock=lambda:now[0])
guard.admission();check('measured20of22cap',guard.cap==20)
guard.check();n=samples[0];now[0]=.5;busy[0]=21;guard.check();check('periodic_not_continuous_sampling',samples[0]==n)
now[0]=1.1
try:guard.check();bad=False
except res.RuntimeResourceViolation:bad=True
check('runtime_totalCPU_rise_aborts_only_owned_call',bad)
busy[0]=19.5
try:guard.admission(additional=1);bad=False
except res.ResourceDeferred:bad=True
check('admission_insufficientCPU_deferred',bad)
busy[0]=5;ram[0]=5.8
try:guard.admission();bad=False
except res.ResourceDeferred:bad=True
check('preimport5point9_deferred',bad)
ram[0]=4.99
try:guard.check();bad=False
except res.RuntimeResourceViolation:bad=True
check('runtime5GiB_abort',bad)
ram[0]=8;guard.admission(additional=2,minimum_gib=7.1);check('parallel_admission_mock',True)
check('scope_discloses_periodic_guarantee', 'not continuous' in guard.report()['scope'])

# Execute the exact original learning_calls function without importing its
# numerical module or worker.run. warm_manifest=None avoids its np-only branch.
tree=ast.parse((R/'worker_template.py').read_text(encoding='utf-8-sig'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='learning_calls')
space={};exec(compile(ast.Module(body=[node],type_ignores=[]),str(R/'worker_template.py'),'exec'),space)
events=[];directory=H/'MOCK_PRIVATE';directory.mkdir(exist_ok=True)
class Rows(list):
    def __getitem__(self,k):return Rows([list.__getitem__(self,i) for i in k]) if isinstance(k,list) else list.__getitem__(self,k)
class MockNP:
    @staticmethod
    def savez(path,**kw):events.append('savez:'+path.name);path.write_text(json.dumps(kw),encoding='utf-8')
    @staticmethod
    def save(path,v):events.append('save:'+path.name);path.write_text(json.dumps(v),encoding='utf-8')
class MockModel:
    def __init__(self,name):self.name=name
    def save(self,path):events.append('model:'+path.name);path.write_text('MOCK_NOT_A_MODEL:'+self.name,encoding='utf-8')
    def predict(self,x,parent):return parent
class MockModule:
    np=MockNP
    @staticmethod
    def fit_predict(*args,**kw):
        if kw.get('selection_y') is not None:
            events.append('selection_return')
            return dict(model=MockModel('selected'),terminal_model=MockModel('terminal'),curves=[dict(epoch=0)],diagnostics=dict(mock=True),selected_settings=dict(epochs=0))
        events.append('refit_enter')
        check('selection_all_states_saved_before_refit',all((directory/n).exists() for n in ['selected.pt','selection_terminal.pt','selected_INPUT.npz','selected_EXPECTED.npy','selection_CURVES.json','selection_DIAGNOSTICS.json','selection_PERSISTED.json']))
        raise RuntimeError('MOCK_REFIT_RESOURCE_FAILURE')
probe_calls=[]
run.fixed_probe_diagnostics=lambda module,model,fit_x:probe_calls.append(model.name) or dict(mock=True,no_additional_fit=True)
state=dict(phase='input',completed_stages=[]);proxy=run.StagePersistProxy(MockModule,directory,state)
x=Rows([[i] for i in range(6)]);y=Rows([[1,2] for _ in range(5)]+[[float('nan'),float('nan')]])
indices=dict(selection_train_idx=[0,1,2],selection_valid_idx=[3,4],train_idx=[0,1,2,3,4],valid_idx=[5]);parents=dict(selection_train_oof=Rows([[1,2]]*3),selection_valid_pred=Rows([[1,2]]*2),train_oof=Rows([[1,2]]*5),valid_pred=Rows([[1,2]]))
try:space['learning_calls'](proxy,dict(arm='pool_then_decode'),x,y,parents,['mock'],indices,2026100307);failed=False
except RuntimeError as error:
    failed=True;run.identity=lambda:dict(pid=123,create_time=1.,executable='mock.exe',cmdline=['mock.exe','mock.py'],argv=['mock.py'],source_sha256='mock',helper_sha256='mock')
    run.record_failure(directory,state,guard,error)
check('refit_failure_does_not_erase_selection',failed and state['completed_stages']==['selection'] and state['phase']=='refit')
check('missing_refit_not_invented',not (directory/'refit.pt').exists() and not (directory/'refit_terminal.pt').exists())
receipt=json.loads((directory/'FAILURE.json').read_text());check('failure_receipt_phase_completed_identity',receipt['phase']=='refit' and receipt['completed_stages']==['selection'] and receipt['identity']['cmdline']==['mock.exe','mock.py'])
check('no_cold_before_second_stage',not any('COLD' in p.name for p in directory.iterdir()))
check('thin_wrapper_original_function_invoked_twice',events.count('selection_return')==1 and events.count('refit_enter')==1)
check('selected_and_terminal_no_fit_probe_called',probe_calls==['selected','terminal'] and (directory/'selection_FIXED_PROBE.json').exists())
marker=directory/'MOCK_START.json'
if not marker.exists():run.exclusive_start(marker,dict(mock=True))
try:run.exclusive_start(marker,dict(mock=True));bad=False
except FileExistsError:bad=True
check('exclusive_start_rejects_repetition',bad)
try:run.gate();bad=False
except ValueError:bad=True
check('no_ROOT_GATE_no_official_launch',bad)

source=(H/'run.py').read_text(encoding='utf-8-sig');parsed=ast.parse(source)
imports=[n for n in ast.walk(parsed) if isinstance(n,(ast.Import,ast.ImportFrom))]
check('helper_never_directly_imports_numpy_torch',not any((isinstance(n,ast.Import) and any(a.name.split('.')[0] in ('numpy','torch') for a in n.names)) or (isinstance(n,ast.ImportFrom) and n.module.split('.')[0] in ('numpy','torch')) for n in imports))
check('main_loaded_then_reuse_numpy',source.index("module=load(H/'main.py','_original_adapter');np=module.np")>source.index('guard.admission()'))
check('identity_actual_cmdline_exe_create_time_and_argv',all(s in source for s in ['p.cmdline()','p.exe()','p.create_time()','argv=list(sys.argv)']))
check('cold_native_child_admission_and_exclusive_start',"guard.admission(additional=1,minimum_gib=5.9)" in source and "label+'_COLD_START.json'" in source)
check('dynamic_parallel_launcher_receipts',"running[arm]=(child,log)" in source and 'launch_receipt(child,cmd' in source)
check('preserved_pair_budget', 'actual_passes' in source and '>720' in source and '>23040' in source)
check('resource_defer_zero_fit_resume',"def resume_cold(arm)" in source and 'no fit recovery' in source)
check('fixedprobe_order_label_transfer_bypass_no_reselection',all(s in source for s in ['legal_fit_label_reverse_permutation','zero_transfer','zero_label_and_transfer_query_bypass','no_checkpoint_reselection=True']))
check('fixedprobe_restore_original_graph_functions',all(s in source for s in ['finally:','net.pool_before_decode=original_order','net.transfer.forward=original_transfer','net.label.forward=original_label']))
check('scientific_main_not_imported_by_mechanical_tests',not any('original_adapter' in k or '_aggregation_order_graph' in k for k in sys.modules))
report=dict(status='MOCK_AND_STATIC_MECHANICAL_CONTRACTS_PASSED',count=len(passed),contracts=passed,new_official_data_decodes=0,new_real_model_loads=0,new_real_fits=0,new_generated_learner_fits=0,mock_stage_fit_calls=2,tests_scope='Generated mock returns and AST source contracts only; no actual scheduler/cold process launch',helper_sha256=hashlib.sha256((H/'run.py').read_bytes()).hexdigest(),resource_sha256=hashlib.sha256((H/'resource_guard.py').read_bytes()).hexdigest(),test_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),original_worker_sha256=hashlib.sha256((R/'worker_template.py').read_bytes()).hexdigest())
(H/'MECHANICAL_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(dict(status=report['status'],count=len(passed),new_real_fits=0)))
