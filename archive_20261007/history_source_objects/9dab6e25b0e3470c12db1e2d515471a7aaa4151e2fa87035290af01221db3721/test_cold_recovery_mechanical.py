"""Mock fault branches only. No numpy/torch/main/model imports or real launches."""
import sys,pathlib,json,hashlib,ast,importlib.util,uuid
sys.dont_write_bytecode=True
H=pathlib.Path(__file__).resolve().parent
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
run=load(H/'run.py','_mock_v2_helper');a=run.attempts
root=H/'MOCK_COLD_RECOVERY'/uuid.uuid4().hex;root.mkdir(parents=True)
passed=[]
def check(name,v):
    if not bool(v):raise AssertionError(name)
    passed.append(name)
def ident(pid,created=1.):return dict(pid=pid,create_time=created,executable='mock.exe',cmdline=['mock.exe','cold.py'],argv=['cold.py'],helper_sha256='mock',source_sha256='mock')
live={};lookup=lambda pid:live.get(pid)
check('absentPID_exit_proof',a.inspect_identity(ident(101),lookup)['exited'])
live[101]=ident(101,2.);check('reusedPID_old_identity_exited',a.inspect_identity(ident(101),lookup)['exited'])
live[101]=ident(101);check('same_identity_live_rejected',not a.inspect_identity(ident(101),lookup)['exited'])
live[101]['cmdline']=['different'];check('samePID_create_even_changedcmdline_live',not a.inspect_identity(ident(101),lookup)['exited']);live.clear()
try:a.inspect_identity(dict(pid=1),lookup);bad=False
except ValueError:bad=True
check('incomplete_oldidentity_failclosed',bad)
d=root/'arm';d.mkdir()
old=ident(101)
a.write_exclusive(d/'selected_COLD_START.json',old);old_start=(d/'selected_COLD_START.json').read_bytes()
first=a.new_attempt(d,'selected',lookup,ident(201));check('started_noFRESH_unique_recovery_attempt',first.name.startswith('attempt_') and (first/'INTENT.json').exists())
check('legacySTART_preserved_no_fakeReceipt',(d/'selected_COLD_START.json').read_bytes()==old_start and not (d/'selected_COLD_RECEIPT.json').exists())
a.write_exclusive(first/'START.json',ident(102));a.write_exclusive(first/'FAILURE.json',dict(mock_failure='afterSTART_beforeFRESH'))
second=a.new_attempt(d,'selected',lookup,ident(202));check('started_incomplete_attempt_retry_identity_unique',first!=second and (first/'FAILURE.json').exists())
(d/'refit_FRESH.npy').write_bytes(b'ORPHAN_OLD_NOT_NPY');a.write_exclusive(d/'refit_COLD_START.json',ident(103));orphan=(d/'refit_FRESH.npy').read_bytes()
third=a.new_attempt(d,'refit',lookup,ident(203));check('orphanFRESH_is_copied_and_preserved',(third/'LEGACY_ORPHAN_FRESH.npy').read_bytes()==orphan and (d/'refit_FRESH.npy').read_bytes()==orphan)
check('orphan_requires_new_independent_reload',a.read(third/'INTENT.json')['independent_targetfree_reload_required'] and not (third/'RECEIPT.json').exists())
a.write_exclusive(third/'START.json',ident(104));(third/'FRESH.npy').write_bytes(b'ATTEMPT_INTERRUPTED_AFTER_FRESH');a.write_exclusive(third/'FAILURE.json',dict(mock_failure='afterFRESH_beforeReceipt'))
fourth=a.new_attempt(d,'refit',lookup,ident(204));check('FRESH_withoutReceipt_can_new_attempt',fourth!=third and (third/'FRESH.npy').read_bytes()==b'ATTEMPT_INTERRUPTED_AFTER_FRESH')
check('no_old_receipt_synthesized',not (third/'RECEIPT.json').exists() and not (d/'refit_COLD_RECEIPT.json').exists())
a.write_exclusive(second/'START.json',ident(105));live[105]=ident(105)
try:a.new_attempt(d,'selected',lookup,ident(205));bad=False
except RuntimeError:bad=True
check('live_previous_attempt_rejects_zero_fit_retry',bad);live.clear()
lockhome=root/'lock';lockhome.mkdir();a.write_exclusive(lockhome/'COLD_RESOURCE_LOCK.json',dict(identity=ident(106),token='old'));lockbytes=(lockhome/'COLD_RESOURCE_LOCK.json').read_bytes()
token=a.acquire_lock(lockhome,ident(206),lookup);archived=list((lockhome/'COLD_LOCK_HISTORY').glob('stale_*.json'))
check('stale_lock_archived_preserves_ownership_receipt',any(p.read_bytes()==lockbytes for p in archived))
check('stale_lock_exit_proof_persisted',any(p.name.endswith('_EXIT_PROOF.json') for p in archived))
live[206]=ident(206)
try:a.acquire_lock(lockhome,ident(207),lookup);bad=False
except RuntimeError:bad=True
check('live_lock_samearm_resume_mutex_rejects',bad)
try:a.release_lock(lockhome,'wrong_token');bad=False
except ValueError:bad=True
check('wrong_lock_token_never_removes_owner',bad and (lockhome/'COLD_RESOURCE_LOCK.json').exists())
released=a.release_lock(lockhome,token);check('released_lock_history_preserved',released.exists() and not (lockhome/'COLD_RESOURCE_LOCK.json').exists());live.clear()

# Authenticate mock persisted states with stdlib hashes; no actual model load.
states=root/'states';states.mkdir()
for stage,names in [('selection',('selected','selection_terminal')),('refit',('refit','refit_terminal'))]:
    files=[stage+'_CURVES.json',stage+'_DIAGNOSTICS.json',stage+'_SETTINGS.json']+[name+suffix for name in names for suffix in ('.pt','_INPUT.npz','_EXPECTED.npy')]
    for name in files:(states/name).write_bytes(('MOCK_ONLY:'+name).encode())
    a.write_exclusive(states/(stage+'_PERSISTED.json'),dict(status='SUCCESSFUL_STAGE_PERSISTED',stage=stage,file_sha256={name:run.sha(states/name) for name in files}))
check('persisted_all_stage_hashes_authenticate_before_reload',run.verify_persisted(states))
saved=(states/'selected_EXPECTED.npy').read_bytes();(states/'selected_EXPECTED.npy').write_bytes(b'CORRUPT')
try:run.verify_persisted(states);bad=False
except ValueError:bad=True
check('corrupt_expected_rejected_no_receipt_forgery',bad)
(states/'selected_EXPECTED.npy').write_bytes(saved);receipt=(states/'refit_PERSISTED.json').read_bytes();(states/'refit_PERSISTED.json').unlink()
try:run.verify_persisted(states);bad=False
except ValueError:bad=True
check('missing_stage_receipt_rejected_not_invented',bad and not (states/'refit_PERSISTED.json').exists())
(states/'refit_PERSISTED.json').write_bytes(receipt)
# Exercise resume's live-arm/live-resume branches directly with mock gate and
# identities; both reject before any main import or real checkpoint load.
fakehome=root/'resumehome';arm=fakehome/'PRIVATE'/'pool_then_decode';arm.mkdir(parents=True)
for p in states.iterdir():(arm/p.name).write_bytes(p.read_bytes())
a.write_exclusive(arm/'FIT_COMPLETE.json',dict(mock=True));a.write_exclusive(arm/'START.json',ident(301))
saved_home=run.H;saved_gate=run.gate;saved_guard=run.new_guard;saved_lookup=run.process_lookup;saved_identity=run.identity
run.H=fakehome;run.gate=lambda:dict(mock_only=True);run.new_guard=lambda:run.resources.PeriodicGuard(lambda:8.,lambda:5.,22);run.process_lookup=lookup;run.identity=lambda:ident(303)
live[301]=ident(301)
try:run.resume_cold('pool_then_decode');bad=False
except RuntimeError:bad=True
check('direct_resume_live_original_arm_rejected_before_main',bad);live.clear()
a.write_exclusive(arm/'COLD_RESOURCE_LOCK.json',dict(token='live_resume',identity=ident(302)));live[302]=ident(302)
try:run.resume_cold('pool_then_decode');bad=False
except run.resources.ResourceDeferred:bad=True
check('direct_samearm_live_resume_mutex_rejected_before_main',bad)
run.H=saved_home;run.gate=saved_gate;run.new_guard=saved_guard;run.process_lookup=saved_lookup;run.identity=saved_identity;live.clear()
source=(H/'run.py').read_text(encoding='utf-8');tree=ast.parse(source)
check('resume_authenticates_before_main_import',source.index('verify_persisted(directory)',source.index('def resume_cold'))<source.index("module=load(H/'main.py','_zero_fit_cold_resume')"))
check('samearm_original_worker_live_rejected',"Original same-arm worker still live" in source)
check('fresh_not_cached_always_new_attempt_reload',"attempt=attempts.new_attempt" in source and 'if not fresh_path.exists()' not in source)
check('attempt_output_and_receipt_hash_binding',all(x in source for x in ['output_sha256','input_sha256','model_sha256',"attempt_id=attempt.name"]))
check('unique_START_not_legacy_fixed_START',"exclusive_start(attempt/'START.json'" in source and "exclusive_start(directory/(label+'_COLD_START.json')" not in source)
check('no_science_or_numerical_imports_by_test',not any(k in sys.modules for k in ('torch','numpy','_aggregation_order_graph')))
check('no_actual_launch_or_gate_in_tests',not (H/'ROOT_GATE.json').exists())
report=dict(status='V2_ZERO_FIT_COLD_RECOVERY_MOCK_CONTRACTS_PASSED',count=len(passed),contracts=passed,official_data_decodes=0,real_model_loads=0,real_fits=0,generated_learner_fits=0,actual_process_launches=0,scope='Mock identity/fault/artifact tests plus AST; no real cold learner execution or scheduler guarantee',helper_sha256=run.sha(H/'run.py'),cold_attempts_sha256=run.sha(H/'cold_attempts.py'),test_sha256=run.sha(__file__),previous27_contracts_reused_as_new_v2_validation=False)
(H/'COLD_RECOVERY_MECHANICAL_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(dict(status=report['status'],count=len(passed),real_fits=0)))
