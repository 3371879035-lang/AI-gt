"""Injected stdlib launch-ledger contracts; no real process launch/model/data."""
import pathlib,tempfile,importlib.util,contextlib,types,json,hashlib,ast
H=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_reservations_test',H/'reservations.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
@contextlib.contextmanager
def lock(home):yield
owner=dict(pid=1,create_time=10.,executable='D:/python/python.exe',cmdline=['owner'],rss_gib=.01)
cmd=['D:/python/python.exe','-X','utf8','-B','worker.py','--fit-arm','A','--reservation-token','{reservation_token}'];groups=[]
with tempfile.TemporaryDirectory(dir=H) as temp:
 home=pathlib.Path(temp);processes={1:owner};resource=[6.8,0.];calls=[]
 def lookup(pid):return processes.get(pid)
 def launch(c):
  pid=2+len(calls);calls.append(c);processes[pid]=dict(pid=pid,create_time=100.,executable=c[0],cmdline=c,rss_gib=.5);return types.SimpleNamespace(pid=pid)
 a=m.Launcher(home,lookup,lambda:tuple(resource),owner,clock=lambda:100.,lock=lock)
 c,e=a.launch(cmd,home/'A_START.json','helper','source',launch);assert len(calls)==1
 ledger=json.loads((home/'LEDGER.json').read_text('utf-8'));assert abs(a.outstanding(ledger)[0]-.9)<1e-12 and a.outstanding(ledger)[1]==1
 groups.append('liveRSS_unmaterialized_memory_and_pendingnative')
 processes[2]['rss_gib']=.1;resource[:]=[6.2,0.]
 try:a.launch([('B' if v=='A' else v) for v in cmd],home/'B_START.json','helper','source',launch)
 except m.Deferred:pass
 else:raise AssertionError('Secondstart oversubscribed RAM')
 assert len(calls)==1;processes[2]['rss_gib']=.5;groups.append('second_start_RAM_pending_reserve_blocks')
 (home/'A_START.json').write_text(json.dumps({**processes[2],'helper_sha256':'helper','source_sha256':'source'}),'utf-8')
 assert abs(a.outstanding(ledger)[0]-.9)<1e-12 and a.outstanding(ledger)[1]==0;resource[:]=[6.4,20.]
 try:a.launch([('B' if v=='A' else v) for v in cmd],home/'B_START.json','helper','source',launch)
 except m.Deferred:pass
 else:raise AssertionError('CPU20cap')
 resource[:]=[8.,0.];a.launch([('B' if v=='A' else v) for v in cmd],home/'B_START.json','helper','source',launch);assert len(calls)==2
 groups.append('verifiedSTART_pendingnative_materialization_second_start')
 try:a.launch(cmd,home/'A_START.json','helper','source',launch)
 except m.IdentityUnknown:pass
 else:raise AssertionError('Duplicate')
 groups.append('duplicate_start_forbidden')
 ledger=json.loads((home/'LEDGER.json').read_text('utf-8'));processes[2]['create_time']=101.
 try:a.outstanding(ledger)
 except m.IdentityUnknown:pass
 else:raise AssertionError('ReusedPID')
 processes[2]['create_time']=100.;processes[2]['cmdline']=['wrong']
 try:a.outstanding(ledger)
 except m.IdentityUnknown:pass
 else:raise AssertionError('Cmd')
 groups.append('PIDreuse_creation_exactcmd_failclosed')
 del processes[2];del processes[3];assert a.outstanding(ledger)==(0.,0)
 groups.append('proved_exit_retained_without_foreignmutation')
 # Launch may have occurred before exception: keep unlaunched full reservation.
 other=home/'exception';other.mkdir();a=m.Launcher(other,lookup,lambda:(8.,0.),owner,clock=lambda:100.,lock=lock)
 def bad(c):raise RuntimeError('Uncertain launch')
 try:a.launch(cmd,other/'START.json','helper','source',bad)
 except RuntimeError:pass
 else:raise AssertionError('Exception')
 l=json.loads((other/'LEDGER.json').read_text('utf-8'));assert a.outstanding(l)==(1.4,1)
 groups.append('exception_preserves_full_uncertain_reservation_no_retry')
 processes[1]['create_time']=999.
 try:a.outstanding(l)
 except m.IdentityUnknown:pass
 else:raise AssertionError('Staleowner')
 processes[1]['create_time']=10.;groups.append('unlaunched_staleowner_failclosed')
 @contextlib.contextmanager
 def collision(home):raise m.Deferred('mutexbusy');yield
 a=m.Launcher(other,lookup,lambda:(8.,0.),owner,lock=collision)
 try:a.launch(cmd,other/'SECOND.json','helper','source',launch)
 except m.Deferred:pass
 else:raise AssertionError('Mutexcollision')
 groups.append('kernel_mutex_collision_injected_no_launch')
# Sequential injected registrations model the second claimant after lock
# serialization. Both claims cannot commit the same live PID; source holds
# outstanding->Popen->lookup->uniqueness->registration in one kernel transaction.
with tempfile.TemporaryDirectory(dir=H) as temp:
    home=pathlib.Path(temp);procs={1:dict(owner)};count=[0]
    def duplicate(c):
        count[0]+=1;procs[8]=dict(pid=8,create_time=100.,executable=c[0],cmdline=c,rss_gib=.5);return types.SimpleNamespace(pid=8)
    a=m.Launcher(home,lambda p:procs.get(p),lambda:(9.,0.),owner,clock=lambda:100.,lock=lock)
    a.launch(cmd,home/'FIRST.json','helper','source',duplicate)
    try:a.launch(cmd,home/'SECOND.json','helper','source',duplicate)
    except m.IdentityUnknown:pass
    else:raise AssertionError('Concurrent claimant duplicatePID registration')
    ledger=json.loads((home/'LEDGER.json').read_text('utf-8'));assert sum(e['state']=='LAUNCHED' for e in ledger['entries'])==1
    assert ledger['entries'][0]['token'] in ledger['entries'][0]['identity']['cmdline']
    groups.append('serialized_concurrentclaim_duplicateidentity_cannot_commit_nonce_bound')
import os,time,uuid
nodes=[v for v in ast.parse((H/'run.py').read_text('utf-8')).body if isinstance(v,ast.FunctionDef) and v.name in ('json_scalar','write_failure_preserved')]
ns=dict(json=json,time=time,uuid=uuid);exec(compile(ast.Module(body=nodes,type_ignores=[]),'<generated failurewriter>','exec'),ns)
with tempfile.TemporaryDirectory(dir=H) as temp:
    directory=pathlib.Path(temp);first=ns['write_failure_preserved'](directory,dict(attempt=1,new_fit_calls=0));old=first.read_bytes()
    second=ns['write_failure_preserved'](directory,dict(attempt=2,new_fit_calls=0));third=ns['write_failure_preserved'](directory,dict(attempt=3,new_fit_calls=0))
    assert first.read_bytes()==old and first!=second!=third and second.exists() and third.exists()
    assert json.loads(second.read_text('utf-8'))['new_fit_calls']==0
    groups.append('first_FAILURE_bytes_preserved_repeated_resume_unique_zero_fit')
for p in H.glob('*.py'):ast.parse(p.read_text('utf-8'))
s=(H/'run.py').read_text('utf-8');assert 'minimum_gib=7.5' not in s and "len(a)!=1100" in s and 'steps>256' in s and '>512' in s and 'verify_launch_reservation()' in s
assert s.index('if not pending and len(results)==2')<s.index("cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--resume-cold',arm]")
assert 'selective_targets' in s and 'np.isnan(y[va]).all()' in s and 'worker.learning_calls' in s and '4678' in s
groups.append('static_Fishr_budget_dev0_label_cold_order_gates')

with tempfile.TemporaryDirectory(dir=H) as temp:
    home=pathlib.Path(temp);procs={1:dict(owner)};calls=[]
    def oldprocess(command):
        calls.append(command);procs[88]=dict(pid=88,create_time=99.,executable=command[0],cmdline=command,rss_gib=.1);return types.SimpleNamespace(pid=88)
    a=m.Launcher(home,lambda pid:procs.get(pid),lambda:(9.,0.),owner,clock=lambda:100.,lock=lock)
    try:a.launch(cmd,home/'FIRST.json','helper','source',oldprocess)
    except m.IdentityUnknown:pass
    else:raise AssertionError('Pre-intent creation replay accepted')
    ledger=json.loads((home/'LEDGER.json').read_text());assert ledger['entries'][0]['state']=='RESERVED' and ledger['entries'][0]['budget_gib']==1.4
    assert a.outstanding(ledger)==(1.4,1)
    groups.append('returned_child_preintent_rejected_uncertain1point4_retained')
assert "held_execution=execution.acquire(R)" in s and "budget=1.4" in s and "open('x',encoding='utf-8')" in s
assert s.index("persist_stage(self.module,result") < s.index("state['phase']='fit_complete_return'")
actual=s[s.index('def actual_arm('):s.index('def resume_cold(')]
assert 'finish_cold(' not in actual and 'FIT_ONLY_REPORT.json' in actual
assert "SCI=H/'science/main.py'" in s and "sha(SCI)!=sha(P/'main.py')" in s
assert (H/'science/main.py').read_bytes()==(H.parent/'main.py').read_bytes()
groups.append('immutable_science_copy_fit_only_exit_before_serial8cold_preserved')

report=dict(status='GENERATED_INJECTED_RESERVATIONS_PASS',groups=groups,actual_process_launches=0,numeric_imports=0,official_fits=0,target_decodes=0,actual_metadata_audit_executions=0,helper_sha256=hashlib.sha256((H/'run.py').read_bytes()).hexdigest(),reservation_sha256=hashlib.sha256((H/'reservations.py').read_bytes()).hexdigest(),scope='Injected lock/identity/resources; actual Windows kernel lock/concurrentprocesses/cold and dev0 metadata audit remain deferred')
(H/'GENERATED_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report))
