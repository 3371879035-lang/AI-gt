"""Pure stdlib injected watchdog and helper-boundary contracts, no child launch."""
import pathlib,importlib.util,os,time,json,ast,hashlib,types,tempfile
H=pathlib.Path(__file__).resolve().parent
def module(name):
    s=importlib.util.spec_from_file_location(name,H/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=module('owned_monitor');r=module('reservations');groups=[]
identity={'pid':os.getpid(),'create_time':100.,'executable':'GENERATED_PYTHON','cmdline':['GENERATED','nonce'],'rss_gib':.1}
records=[];exits=[]
monitor=m.OwnedMonitor(identity,lambda pid:dict(identity),lambda:6.4,records.append,exits.append,identity_same=r.same)
assert monitor.sample() and monitor.samples==1 and monitor.report()['peak_sampled_own_RSS_GiB']==.1 and not exits
groups.append('exact_identity_RAM_RSS_sampling')
monitor=m.OwnedMonitor(identity,lambda pid:{**identity,'create_time':101.},lambda:4.9,records.append,exits.append,identity_same=r.same)
assert not monitor.sample() and not exits and monitor.error is not None
groups.append('PID_birth_mismatch_never_exit_foreign_or_unknown')
monitor=m.OwnedMonitor(identity,lambda pid:{**identity,'cmdline':['wrong']},lambda:4.9,records.append,exits.append,identity_same=r.same)
assert not monitor.sample() and not exits
groups.append('exact_cmd_mismatch_failclosed_no_exit')
monitor=m.OwnedMonitor(identity,lambda pid:None,lambda:4.9,records.append,exits.append,identity_same=r.same)
assert not monitor.sample() and not exits
groups.append('identity_missing_failclosed_no_termination')
monitor=m.OwnedMonitor(identity,lambda pid:dict(identity),lambda:4.99,records.append,exits.append,identity_same=r.same)
assert not monitor.sample() and exits==[74] and records[-1]['only_own_verified_identity']
groups.append('verified_low_RAM_self_exit74_injected')
for value in (float('nan'),float('inf'),-1.):
    calls=[];monitor=m.OwnedMonitor(identity,lambda pid:dict(identity),lambda:value,records.append,calls.append,identity_same=r.same)
    assert not monitor.sample() and not calls and monitor.error is not None
groups.append('nonfinite_sample_failclosed')
calls=[]
def disk_failure(payload):raise OSError('GENERATED_WRITE_FAIL')
monitor=m.OwnedMonitor(identity,lambda pid:dict(identity),lambda:4.9,disk_failure,calls.append,identity_same=r.same)
assert not monitor.sample() and calls==[74]
groups.append('disk_fault_doesnot_disable_verified_self_exit')
calls=[];resources=[6.4,6.3,4.9]
def free():return resources.pop(0) if resources else 4.9
monitor=m.OwnedMonitor(identity,lambda pid:dict(identity),free,records.append,calls.append,period=.01,identity_same=r.same)
monitor.start()
# Simulate a native call occupying the main thread while independent monitor
# observes reserve. exit is injected into a list, never os._exit in this test.
time.sleep(.08);monitor.close();assert calls==[74] and monitor.samples>=3 and not monitor.thread.is_alive()
groups.append('async_monitor_progress_during_simulated_native_call_no_real_exit')
try:monitor.check()
except RuntimeError:pass
else:raise AssertionError('Monitor failure did not reach post-native boundary')
groups.append('post_native_callback_surfaces_monitor_failure')
s=(H/'run.py').read_text('utf-8');tree=ast.parse(s)
actual=next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='actual_arm');actualtext=ast.unparse(actual)
assert 'watchdog.start()' in actualtext and 'finally:\n        watchdog.close()' in actualtext and 'watchdog.check()' in actualtext
assert 'os._exit(code)' in actualtext and 'terminate(' not in actualtext and 'kill(' not in actualtext
assert "actual_LPs=count" in s and "sum(v['actual_LPs'] for v in reports)>4" in s and "len(va)!=689" in s
assert "science_gate=H/'ROOT_SOURCE_GATE.json'" in s and "science_gate_sha256" in s
assert 'module.np' not in s and 'module.Prep' not in s and "label+'.pt'" not in s
assert "decoder.selective_targets" in s and "np.isnan(y[va]).all()" in s and "worker.learning_calls" in s
assert "prediction[:,0]" not in actualtext # Time equality check via final result explicit below
assert "final['prediction'][:,1]" in s
groups.append('static_Iron_adapter_dualgate_budget_boundary_watchdog_lifecycle')
nodes=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='json_scalar'];ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),'<stdlib jsonscalar>','exec'),ns)
class FakeScalar:
    __module__='numpy.generated';ndim=0
    def item(self):return 3.5
assert json.dumps(FakeScalar(),default=ns['json_scalar'])=='3.5'
class FakeArray(FakeScalar):ndim=1
try:ns['json_scalar'](FakeArray())
except TypeError:pass
else:raise AssertionError('Array accepted as scalar')
groups.append('numpy_scalar_only_JSON_repair_injected')
report={'status':'GENERATED_OWNED_MONITOR_PASS','groups':groups,'helper_sha256':hashlib.sha256((H/'run.py').read_bytes()).hexdigest(),'monitor_sha256':hashlib.sha256((H/'owned_monitor.py').read_bytes()).hexdigest(),'official_fits':0,'numeric_imports':0,'actual_process_launches':0,'target_decodes':0,'scope':'Injected identity/RAM/RSS/exit callbacks and stdlib thread only; actual OS self-abort/native HiGHS/concurrent workers/cold children DEFERRED'}
(H/'GENERATED_MONITOR_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({'status':report['status'],'groups':len(groups)}))
