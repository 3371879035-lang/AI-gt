"""Standard-library fixtures only: no real launcher/process/model/data access."""
import copy, hashlib, importlib.util, json, pathlib, tempfile, threading, unittest
P=pathlib.Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('future_controller',P/'source.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def h(v):return hashlib.sha256(str(v).encode()).hexdigest()
class Fixture:
    def __init__(self,store=None):
        self.store=store or m.MemoryLedger();self.now=100.;self.hashes={};self.gates={};self.calls=[];self.live={10:dict(pid=10,create_time=10.,exe='controller',cmdline=['controller'])};self.budget={'available_gib':20.,'busy_cores':0.,'logical_cores':22};self.receipt_ok=True;self.lookup_error=False;self.bad_launch=False;self.launch_exception=False;self.missing_stage=False;self.bad_stage_identity=False;self.lock=threading.RLock()
    def binding(self,path):self.hashes.setdefault(path,h(path));return dict(path=path,sha256=self.hashes[path])
    def lookup(self,pid):
        if self.lookup_error and pid!=10:raise PermissionError('synthetic AccessDenied')
        return copy.deepcopy(self.live.get(pid))
    def launch(self,v):
        with self.lock:
            st=self.store.snapshot();assert st['reservations'];assert st['jobs'][v['job_id']]['phase'] in ('running','cold_pending')
            if isinstance(self.store,m.MemoryLedger):assert any(k[0]==v['kind'] for k in self.store.starts)
            else:assert list((self.store.home/'STARTS').glob('*.json'))
            self.calls.append(copy.deepcopy(v))
            if self.launch_exception:raise RuntimeError('launch uncertain')
            pid=200+len(self.calls);i=dict(pid=pid,create_time=200.+pid,exe=v['argv'][0],cmdline=copy.deepcopy(v['argv']));self.live[pid]=copy.deepcopy(i)
            if self.bad_launch:self.live[pid]['create_time']+=1
            return dict(identity=i,intent_id=v['intent_id'],nonce=v['nonce'])
    def stages(self,spec,who):
        z={'original_identity':copy.deepcopy(who),'preserved_failures':[self.binding('old_failure_'+spec['job_id'])]}
        for stage in ('selection','refit'):
            path=spec['job_id']+'_'+stage+'_persisted';self.binding(path)
            z[stage]=dict(status='SUCCESSFUL_STAGE_PERSISTED',helper_sha256=spec['helper']['sha256'],file_sha256={path:self.hashes[path]})
        if self.missing_stage:z.pop('refit')
        if self.bad_stage_identity:z['original_identity']['create_time']+=1
        return z
    def controller(self):return m.Controller(self.store,clock=lambda:self.now,hash_reader=lambda p:self.hashes[p],gate_reader=lambda p:copy.deepcopy(self.gates[p]),resource=lambda:copy.deepcopy(self.budget),process_lookup=self.lookup,launcher=self.launch,stage_checker=self.stages,receipt_checker=lambda a,b,c:self.receipt_ok,process_inventory=lambda:copy.deepcopy(list(self.live.values())),epoch_clock=lambda:100.,controller_identity=dict(pid=10,create_time=10.,exe='controller',cmdline=['controller']))
    def spec(self,j,family='family_a',slots=1):
        b=lambda role:self.binding('D:/generated/'+j+'/'+role)
        v=dict(job_id=j,family=family,model_decision=b('model_decision'),root_review=b('root_review'),root_gate=b('root_gate'),helper=b('helper.py'),protocol=b('protocol.json'),source_files={},input_files={'generated_input':self.binding('generated_input')['sha256']},python_prefix=[],fit_argv=[],resume_arm='generated_arm',learner_slots=slots,resources=dict(native_threads=1,cpu_total_cap=20,reserve_gib=5.,preimport_gib=5.9,per_learner_gib=1.4,profile=None))
        v['source_files']={v[k]['path']:v[k]['sha256'] for k in ('helper','protocol')};v['python_prefix']=['generated_python','-X','utf8','-B',v['helper']['path']];v['fit_argv']=v['python_prefix']+['--arm','generated_arm'];self.seal(v);return v
    def seal(self,v):self.gates[v['root_gate']['path']]=dict(status='ROOT_APPROVED_FROZEN_CONTROLLER_JOB',bound_job={k:copy.deepcopy(x) for k,x in v.items() if k!='root_gate'},cold_target_free=True,automatic_fit_retry=False)
    def ready(self,j='job_a',family='family_a',slots=1):
        c=self.controller();v=self.spec(j,family,slots);c.propose(j,family,v['model_decision']);c.reviewed(j,v['root_review']);c.frozen(j,v);c.ready(j);return c,v
    def persisted(self,j='job_a',family='family_a'):
        c,v=self.ready(j,family);assert c.tick_fit()=='LAUNCHED';c.persisted(j);return c,v
    def exit_fit(self,j='job_a'):
        ident=self.store.snapshot()['jobs'][j]['fit_identity'];self.live.pop(ident['pid'],None)
    def receipt(self):
        st=self.store.snapshot();t=st['cold_active'];v=st['jobs'][t['job_id']]['spec'];return dict(attempt_id=t['attempt_id'],identity=copy.deepcopy(t['identity']),helper_sha256=v['helper']['sha256'],new_fit_calls=0,target_free=True,receipt_binding=self.binding('cold_receipt_'+t['attempt_id']),verified_state_count=4,expected_state_count=4)

class Contracts(unittest.TestCase):
    def test_phase_history_and_bound_model_decision(self):
        f=Fixture();c,v=f.ready();self.assertEqual([x['phase'] for x in f.store.snapshot()['events']],['proposal','reviewed','frozen','ready']);self.assertTrue(all('time' in x and x['reason'] for x in f.store.snapshot()['events']))
    def test_hash_drift_blocks_ready_and_launch(self):
        f=Fixture();c,v=f.ready();f.hashes[v['helper']['path']]=h('drift')
        with self.assertRaises(m.Rejected):c.tick_fit()
        self.assertEqual(f.calls,[])
    def test_input_hash_drift_blocks(self):
        f=Fixture();c,v=f.ready();f.hashes['generated_input']=h('bad')
        with self.assertRaises(m.Rejected):c.tick_fit()
    def test_root_gate_semantics_required(self):
        f=Fixture();c,v=f.ready();f.gates[v['root_gate']['path']]['status']='author_ready'
        with self.assertRaises(m.Rejected):c.tick_fit()
    def test_exact_model_decision_ancestry(self):
        f=Fixture();c,v=f.ready();v['model_decision']=f.binding('another');f.seal(v)
        with self.assertRaises(m.Rejected):c.frozen('job_a',v)
    def test_start_and_reservation_precede_launcher(self):
        f=Fixture();c,v=f.ready();self.assertEqual(c.tick_fit(),'LAUNCHED');self.assertEqual(len(f.store.starts),1);self.assertEqual(f.store.snapshot()['fit_launch_calls'],1)
    def test_competing_controllers_do_not_double_admit(self):
        f=Fixture();a,_=f.ready('a');b,_=f.ready('b');f.budget['available_gib']=6.45;bar=threading.Barrier(2);out=[]
        def work(c):bar.wait();out.append(c.tick_fit())
        ts=[threading.Thread(target=work,args=(c,)) for c in [a,b]]
        for t in ts:t.start()
        for t in ts:t.join()
        self.assertEqual(sorted(out),['LAUNCHED','RESOURCE_DEFERRED']);self.assertEqual(len(f.calls),1)
    def test_resource_capacity_not_universal_two_workers(self):
        f=Fixture();c,v=f.ready('a',slots=3);self.assertEqual(c.tick_fit(),'LAUNCHED');self.assertEqual(f.store.snapshot()['reservations']['fit_a']['cores'],3)
    def test_initial_ready_family_portfolio(self):
        f=Fixture();f.ready('a','family_a');f.ready('b','family_b');c=f.controller();v=f.spec('c','family_c');c.propose('c','family_c',v['model_decision']);c.reviewed('c',v['root_review']);c.frozen('c',v)
        with self.assertRaises(m.Rejected):c.ready('c')
    def test_memory_reserve_and_preimport(self):
        for free in [5.,5.8,6.39]:
            f=Fixture();c,v=f.ready();f.budget['available_gib']=free;self.assertEqual(c.tick_fit(),'RESOURCE_DEFERRED')
    def test_cpu_twenty_and_two_core_reserve(self):
        f=Fixture();c,v=f.ready();f.budget['busy_cores']=20.;self.assertEqual(c.tick_fit(),'RESOURCE_DEFERRED');f.budget.update(logical_cores=8,busy_cores=6.);self.assertEqual(c.tick_fit(),'RESOURCE_DEFERRED')
    def test_native_one_and_unapproved_profile_rejected(self):
        for field,val in [('native_threads',2),('per_learner_gib',.5)]:
            f=Fixture();c,v=f.ready();v['resources'][field]=val;f.seal(v)
            with self.assertRaises(m.Rejected):c.validate(v)
    def test_separately_bound_measured_profile(self):
        f=Fixture();c,v=f.ready();v['resources']['per_learner_gib']=1.;v['resources']['profile']=f.binding('approved_measured_profile');f.seal(v);self.assertEqual(c.validate(v)['resources']['per_learner_gib'],1.)
    def test_launch_identity_reuse_fails_closed(self):
        f=Fixture();c,v=f.ready();f.bad_launch=True;self.assertEqual(c.tick_fit(),'INDETERMINATE');st=f.store.snapshot();self.assertEqual(st['jobs']['job_a']['phase'],'failed');self.assertTrue(st['reservations'])
    def test_accessdenied_unknown_owner(self):
        f=Fixture();c,v=f.persisted();f.lookup_error=True;c.request_cold('job_a');self.assertEqual(c.tick_cold(),'OWNER_UNKNOWN');self.assertEqual(len(f.calls),1)
    def test_live_owner_wait_then_exit_resume(self):
        f=Fixture();c,v=f.persisted();c.request_cold('job_a');self.assertEqual(c.tick_cold(),'OWNER_ALIVE');f.exit_fit();self.assertEqual(c.tick_cold(),'LAUNCHED');self.assertEqual(f.calls[-1]['argv'][-2:],['--resume-cold','generated_arm'])
    def test_pid_reuse_proves_old_exit_not_current_identity(self):
        f=Fixture();c,v=f.persisted();old=f.store.snapshot()['jobs']['job_a']['fit_identity'];f.live[old['pid']]['create_time']+=1;c.request_cold('job_a');self.assertEqual(c.tick_cold(),'LAUNCHED')
    def test_same_pid_create_but_command_drift_failclosed(self):
        f=Fixture();c,v=f.persisted();old=f.store.snapshot()['jobs']['job_a']['fit_identity'];f.live[old['pid']]['cmdline']=['different'];c.request_cold('job_a');self.assertEqual(c.tick_cold(),'OWNER_UNKNOWN')
    def test_missing_stage_cannot_resume(self):
        f=Fixture();c,v=f.ready();c.tick_fit();f.missing_stage=True
        with self.assertRaises(m.Rejected):c.persisted('job_a')
        with self.assertRaises(m.Rejected):c.request_cold('job_a')
    def test_wrong_stage_original_identity_rejected(self):
        f=Fixture();c,v=f.ready();c.tick_fit();f.bad_stage_identity=True
        with self.assertRaises(m.Rejected):c.persisted('job_a')
    def test_scientific_failed_job_never_retries(self):
        f=Fixture();c,v=f.ready();c.tick_fit();f.exit_fit();self.assertEqual(c.reap_fit('job_a'),'EXIT_PROVED')
        with self.assertRaises(m.Rejected):c.ready('job_a')
        self.assertEqual(c.tick_fit(),'NO_READY_TASK');self.assertEqual(len(f.calls),1)
    def test_launch_exception_retains_intent_no_retry(self):
        f=Fixture();c,v=f.ready();f.launch_exception=True;self.assertEqual(c.tick_fit(),'INDETERMINATE');self.assertEqual(c.tick_fit(),'NO_READY_TASK');self.assertTrue(f.store.snapshot()['reservations'])
    def test_wait_bounded_sixty(self):
        f=Fixture();c,v=f.persisted();c.request_cold('job_a');f.now+=60;self.assertEqual(c.tick_cold(),'DEFERRED');self.assertEqual(len(f.calls),1)
        with self.assertRaises(m.Rejected):c.request_cold('job_a',61)
    def test_fifo_one_token_and_wait_expiry_while_held(self):
        f=Fixture();a,v=f.persisted('a');b,w=f.persisted('b');f.exit_fit('a');f.exit_fit('b');a.request_cold('a');b.request_cold('b');self.assertEqual(a.tick_cold(),'LAUNCHED');self.assertEqual(b.tick_cold(),'TOKEN_HELD');f.now+=60;self.assertEqual(b.tick_cold(),'DEFERRED');self.assertEqual(f.store.snapshot()['jobs']['b']['cold_status'],'DEFERRED');self.assertTrue(f.store.snapshot()['cold_active'])
    def test_cold_whitelist_no_fit_or_pair(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();c.request_cold('job_a');c.tick_cold();argv=f.calls[-1]['argv'];self.assertNotIn('--arm',argv);self.assertNotIn('--pair',argv);self.assertEqual(f.calls[-1]['new_fit_calls'],0)
    def test_stage_hash_drift_blocks_cold(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();c.request_cold('job_a');f.hashes['job_a_refit_persisted']=h('drift')
        with self.assertRaises(m.Rejected):c.tick_cold()
        self.assertEqual(len(f.calls),1)
    def test_cold_resources_rechecked(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();c.request_cold('job_a');f.budget['available_gib']=5.5;self.assertEqual(c.tick_cold(),'RESOURCE_DEFERRED')
    def test_old_failure_preserved_and_unique_explicit_requeue(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();first=c.request_cold('job_a');f.now+=60;c.tick_cold();second=c.request_cold('job_a');self.assertNotEqual(first,second);self.assertEqual(f.store.snapshot()['jobs']['job_a']['persisted_proof']['preserved_failures'][0]['sha256'],f.hashes['old_failure_job_a'])
    def test_receipt_requires_owner_exit_and_adapter_verification(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();c.request_cold('job_a');c.tick_cold();rec=f.receipt()
        with self.assertRaises(m.Rejected):c.finish_cold(rec)
        f.live.pop(rec['identity']['pid']);f.receipt_ok=False
        with self.assertRaises(m.Rejected):c.finish_cold(rec)
        f.receipt_ok=True;c.finish_cold(rec);st=f.store.snapshot();self.assertEqual(st['jobs']['job_a']['phase'],'complete');self.assertEqual(st['zero_fit_recovery_calls'],1);self.assertEqual(st['recovery_fit_calls'],0)
    def test_exited_cold_without_receipt_is_not_complete(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();c.request_cold('job_a');c.tick_cold();who=f.store.snapshot()['cold_active']['identity'];f.live.pop(who['pid']);self.assertEqual(c.tick_cold(),'TOKEN_HELD');c.cold_failed_after_exit('missing cold receipt');self.assertEqual(f.store.snapshot()['jobs']['job_a']['phase'],'cold_pending')
    def test_remaining_ready_after_fit_end(self):
        f=Fixture();a,v=f.ready('a');b,w=f.ready('b');f.budget['available_gib']=6.45;self.assertEqual(a.tick_fit(),'LAUNCHED');a.persisted('a');self.assertEqual(b.tick_fit(),'RESOURCE_DEFERRED');f.exit_fit('a');a.reap_fit('a');self.assertEqual(b.tick_fit(),'LAUNCHED');self.assertEqual(len(f.calls),2)
    def test_duplicate_fit_start_failclosed_even_ledger_crash(self):
        f=Fixture();c,v=f.ready();f.store.exclusive_start('fit','job_a',{'synthetic_crash_intent':True})
        with self.assertRaises(m.Rejected):c.tick_fit()
        self.assertEqual(f.calls,[])
    def test_controller_identity_must_be_exact_before_start(self):
        f=Fixture();c,v=f.ready();f.live[10]['create_time']+=1;self.assertEqual(c.tick_fit(),'CONTROLLER_IDENTITY_UNVERIFIED');self.assertEqual(f.store.starts,{})
    def test_clock_backwards_fails_closed(self):
        f=Fixture();c,v=f.persisted();c.request_cold('job_a');f.now-=1
        with self.assertRaises(m.Rejected):c.tick_cold()
        self.assertEqual(len(f.calls),1)
    def test_duplicate_cold_ticket_rejected(self):
        f=Fixture();c,v=f.persisted();c.request_cold('job_a')
        with self.assertRaises(m.Rejected):c.request_cold('job_a')
    def test_cold_receipt_cannot_claim_one_new_fit(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();c.request_cold('job_a');c.tick_cold();r=f.receipt();f.live.pop(r['identity']['pid']);r['new_fit_calls']=1
        with self.assertRaises(m.Rejected):c.finish_cold(r)
        self.assertTrue(f.store.snapshot()['cold_active'])
    def test_wrong_helper_cold_receipt_rejected(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();c.request_cold('job_a');c.tick_cold();r=f.receipt();f.live.pop(r['identity']['pid']);r['helper_sha256']=h('wrong')
        with self.assertRaises(m.Rejected):c.finish_cold(r)
    def test_four_state_count_required(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();c.request_cold('job_a');c.tick_cold();r=f.receipt();f.live.pop(r['identity']['pid']);r.update(verified_state_count=1,expected_state_count=1)
        with self.assertRaises(m.Rejected):c.finish_cold(r)
    def test_no_ready_not_cpu_fill_instruction(self):
        f=Fixture();self.assertEqual(f.controller().tick_fit(),'NO_READY_TASK');self.assertEqual(f.calls,[])
    def test_file_kernel_mutex_and_shared_admission(self):
        with tempfile.TemporaryDirectory(dir=P,prefix='GENERATED_') as home:
            one=m.FileLedger(home);f=Fixture(one);c,v=f.ready('a');f.ready('b');two=m.FileLedger(home)
            with one.transaction():
                with self.assertRaises(m.Busy):
                    with two.transaction():pass
            f.budget['available_gib']=6.45;self.assertEqual(c.tick_fit(),'LAUNCHED');g=f.controller();g.store=two;self.assertEqual(g.tick_fit(),'RESOURCE_DEFERRED');self.assertEqual(len(list((pathlib.Path(home)/'STARTS').glob('fit_*.json'))),1)

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contracts);names=[x.id().split('.')[-1] for x in suite];result=unittest.TextTestRunner(verbosity=2).run(suite)
    out=dict(status='PASS_GENERATED_ONLY' if result.wasSuccessful() else 'FAIL_GENERATED',count=len(names),contracts=names,failures=len(result.failures),errors=len(result.errors),actual_subprocess_launches=0,actual_fit_calls=0,target_decodes=0,checkpoint_loads=0,numeric_imports=0,source_sha256=hashlib.sha256((P/'source.py').read_bytes()).hexdigest(),tests_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),limits=['Injected fake resources/processes/launches/stage/receipt adapters only','Kernel contention tested by two handles in one process; no actual spawned process or production adapter test','No root/peer source approval or real execution gate asserted'])
    (P/'GENERATED_REPORT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
