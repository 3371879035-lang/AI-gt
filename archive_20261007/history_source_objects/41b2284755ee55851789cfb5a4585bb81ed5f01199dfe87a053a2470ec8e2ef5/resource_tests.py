"""Shared admission engineering tests in a separate disposable task-local scope."""
import os,json,shutil,subprocess,sys,tempfile,time
from pathlib import Path
import resource_gate as gate
ROOT=Path(__file__).resolve().parent
PY=Path('D:/python/python.exe')

def child(mode,scope,output):
    scope=Path(scope).resolve();gate.TASK_ROOT=scope;gate.START_LOCK=scope/'WORKER_START.lock'
    owner=gate.identity()
    if mode=='identity':
        gate.save(output,owner);time.sleep(3);return
    if mode=='race':
        target=float(sys.argv[4])
        while time.time()<target:time.sleep(.005)
        with gate.start_lock(owner) as acquired:
            if acquired:time.sleep(.3)
            gate.save(output,dict(acquired=acquired,owner=owner))
        return
    raise ValueError(mode)
def run():
    import psutil,hashlib
    checks=[]
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='resource_engineering_') as temp:
        scope=Path(temp).resolve();assert scope.is_relative_to(ROOT.resolve())
        shutil.copy2(ROOT/'resource_gate.py',scope/'resource_gate.py');shutil.copy2(__file__,scope/'resource_tests.py')
        savedroot,savedlock=gate.TASK_ROOT,gate.START_LOCK;gate.TASK_ROOT=scope;gate.START_LOCK=scope/'WORKER_START.lock'
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
        try:
            ip=scope/'identity.json';p=subprocess.Popen([str(PY),'-X','utf8','-B',str(scope/'resource_tests.py'),'identity',str(scope),str(ip)],creationflags=flags)
            deadline=time.time()+3
            while not ip.exists() and time.time()<deadline:time.sleep(.01)
            real=gate.read(ip);assert gate.alive(real)
            for k in ('a','b'):gate.save(scope/(k+'.json'),dict(running={k:real}))
            assert len(gate.recorded_workers([scope/'a.json',scope/'b.json']))==1
            assert not gate.resource_snapshot([scope/'a.json',scope/'b.json'],limit=1,cpu_limit=100,free_min=0)['start_allowed']
            checks.append(dict(name='real_child_identity_dedup_shared_capacity_denies_at_limit',passed=True))
            # Unknown process inspection cannot be silently treated as dead.
            savedprocess=psutil.Process
            def denied(pid):raise psutil.AccessDenied(pid)
            psutil.Process=denied
            try:
                try:gate.alive(real);raise AssertionError('Unknown identity accepted')
                except gate.IdentityReadUncertain:pass
            finally:psutil.Process=savedprocess
            checks.append(dict(name='identity_AccessDenied_failclosed',passed=True))
            changed=dict(real,created=real['created']-1)
            assert not gate.alive(changed)
            checks.append(dict(name='creation_time_mismatch_before_exe_cmdline_denies',passed=True))
            # Both contenders are real scoped children; one short transaction
            # wins while the other fails closed, without touching the real lock.
            barrier=time.time()+.7;children=[]
            for k in ('one','two'):
                children.append(subprocess.Popen([str(PY),'-X','utf8','-B',str(scope/'resource_tests.py'),'race',str(scope),str(scope/(k+'.json')),str(barrier)],creationflags=flags))
            for proc in children:assert proc.wait(timeout=5)==0
            receipts=[gate.read(scope/(k+'.json')) for k in ('one','two')]
            assert sum(r['acquired'] for r in receipts)==1 and not gate.START_LOCK.exists()
            checks.append(dict(name='two_real_processes_exclusive_start_transaction_one_acquires_exact_release',passed=True))
            # The caller uses a recorded real scoped child as grammar owner.
            # No invalid half file may be auto-deleted or replaced.
            gate.START_LOCK.write_bytes(b'{')
            with gate.start_lock(real) as acquired:assert not acquired
            assert gate.START_LOCK.read_bytes()==b'{' and not gate.lock_status()['complete_identity']
            # This is our exact isolated test fixture, not stale production state.
            gate.START_LOCK.unlink()
            checks.append(dict(name='half_written_lock_preserved_unknown_start_denied',passed=True,isolated_test_fixture=True))
            assert p.wait(timeout=5)==0
            assert not gate.alive(real)
            checks.append(dict(name='only_actual_NoSuchProcess_records_count_dead',passed=True))
        finally:gate.TASK_ROOT=savedroot;gate.START_LOCK=savedlock
    report=dict(status='passed',checks=checks,check_count=len(checks),helper_sha256=hashlib.sha256((ROOT/'resource_gate.py').read_bytes()).hexdigest(),production_lock_touched=False,training_started=False,other_processes_enumerated=False,test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    gate.save(ROOT/'RESOURCE_TESTS.json',report);print(json.dumps(dict(status='passed',check_count=len(checks),helper_sha256=report['helper_sha256'])),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:child(sys.argv[1],sys.argv[2],sys.argv[3])
    else:run()
