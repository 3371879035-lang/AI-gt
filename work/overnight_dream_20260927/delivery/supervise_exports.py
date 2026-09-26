"""Finite, resource-aware delivery queue for already frozen finalists.

No search, tuning, paid service, or competition submission. Process identities
and OS lock prevent duplicate workers after a controller restart.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import subprocess
import time
from datetime import datetime

HERE = Path(__file__).resolve().parent
NIGHT = HERE.parent
sys.path.insert(0, str(NIGHT))
import runner
import psutil

STATE = HERE / 'EXPORT_STATE.json'
IDENTITY = HERE / 'EXPORT_DAEMON.json'


def process_matches(record):
    try:
        p = psutil.Process(record['pid'])
        return p if abs(p.create_time() - record['process_created']) < .1 and p.is_running() else None
    except (psutil.NoSuchProcess, KeyError):
        return None


def capacity(active, peaks):
    # Final training has 2754 rows, versus 2065 in confirmation. Start with a
    # larger estimate, then include the actually observed resident/peak memory.
    vm = psutil.virtual_memory()
    estimate = max(1.25 * 2**30, max(peaks, default=0) * 1.3)
    slots = max(0, int((vm.available - 2.5 * 2**30) // estimate))
    cpu = max(1, (psutil.cpu_count() or 2) - 2)
    return min(cpu, len(active) + slots), {'available_gib': vm.available / 2**30,
        'estimated_worker_gib': estimate / 2**30, 'cpu_cap': cpu, 'reserve_gib': 2.5}


def main():
    HERE.mkdir(exist_ok=True)
    handle = (HERE / 'export_controller.lock').open('a+b')
    handle.seek(0, 2)
    if not handle.tell(): handle.write(b'0'); handle.flush()
    handle.seek(0)
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = runner.read(runner.RUN / 'PROTOCOL.json')
    deadline = datetime.fromisoformat(protocol['deadline']).timestamp()
    finalists = runner.read(NIGHT / 'FINALISTS.json')
    evidence = runner.read(runner.RUN / 'reviews/confirmation_aggregate.json')
    assert evidence['finalists_sha256'] == runner.sha(NIGHT / 'FINALISTS.json')
    assert runner.sha(runner.REPO / 'CURRENT_BEST.json') == finalists['official_pointer_sha256']
    eligible = {r['finalist'] for r in evidence['results'] if r['export_eligible']}
    tasks = [{'finalist': f['id'], 'seed': s} for f in sorted(finalists['finalists'], key=lambda f:f['priority'])
             if f['id'] in eligible for s in finalists['deployment_seeds']]
    active, terminal, assembled, peaks = {}, {}, {}, []
    if STATE.exists():
        old = runner.read(STATE)
        terminal, assembled = old.get('terminal', {}), old.get('assembled', {})
        for key, record in old.get('active', {}).items():
            if process_matches(record): active[key] = record
    runner.write(IDENTITY, {'pid': os.getpid(), 'process_created': psutil.Process().create_time(), 'started_at': runner.now()})
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == 'nt' else 0
    while True:
        for task in tasks:
            key = f"{task['finalist']}/{task['seed']}"
            status = HERE / 'runs' / key / 'status.json'
            if status.exists():
                record = runner.read(status)
                if record.get('status') in ('completed', 'failed'):
                    terminal[key] = record
                    if record.get('peak_rss_bytes'): peaks.append(record['peak_rss_bytes'])
        for key, rec in list(active.items()):
            proc = process_matches(rec)
            if proc:
                try:
                    memory = proc.memory_info()
                    peaks.append(getattr(memory, 'peak_wset', memory.rss))
                except psutil.NoSuchProcess: proc = None
            if proc and (time.time() >= deadline or time.time() - rec['started_epoch'] > 2700):
                proc.terminate()
                try: proc.wait(timeout=10)
                except psutil.TimeoutExpired: proc.kill()
                terminal[key] = {'status': 'failed', 'reason': 'delivery time limit; partial artifacts preserved'}
                proc = None
            if not proc:
                if key not in terminal: terminal[key] = {'status': 'failed', 'reason': 'worker exited without terminal status; inspect log'}
                active.pop(key)
        cap, resources = capacity(active, peaks)
        for task in tasks:
            key = f"{task['finalist']}/{task['seed']}"
            if key in active or key in terminal: continue
            if time.time() >= deadline - 2700:
                terminal[key] = {'status':'failed', 'reason':'new training cutoff reached'}
                continue
            if len(active) >= cap: break
            folder = HERE / 'runs' / key
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / 'worker.log').open('ab') as log:
                p = subprocess.Popen([sys.executable, str(HERE/'export_finalists.py'), 'worker',
                    '--finalist', task['finalist'], '--seed', str(task['seed'])],
                    cwd=str(NIGHT), stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            rec = dict(task, pid=p.pid, process_created=psutil.Process(p.pid).create_time(), started_epoch=time.time())
            active[key] = rec
            # Persist after each spawn so recovery does not launch a duplicate.
            runner.write(STATE, {'stage':'exporting','updated_at':runner.now(),'active':active,'terminal':terminal,'assembled':assembled,'resources':resources})
        for name in eligible:
            if name in assembled: continue
            keys = [f'{name}/{s}' for s in finalists['deployment_seeds']]
            if not all(k in terminal for k in keys) or any(k in active for k in keys): continue
            if not all(terminal[k]['status'] == 'completed' for k in keys):
                assembled[name] = {'status':'failed','reason':'at least one frozen seed failed'}
                continue
            with (HERE / f'assemble_{name}.log').open('ab') as log:
                p = subprocess.run([sys.executable,str(HERE/'export_finalists.py'),'assemble','--finalist',name],
                    cwd=str(NIGHT),stdout=log,stderr=subprocess.STDOUT,creationflags=flags,timeout=120)
            assembled[name] = {'status':'completed' if p.returncode == 0 else 'failed','exit_code':p.returncode,'completed_at':runner.now()}
        done = not active and len(terminal) == len(tasks) and len(assembled) == len(eligible)
        runner.write(STATE, {'stage':'completed' if done else 'exporting','updated_at':runner.now(),
            'deadline':protocol['deadline'],'active':active,'terminal':terminal,'assembled':assembled,'resources':resources,
            'official_score':None,'finalists_sha256':runner.sha(NIGHT/'FINALISTS.json')})
        if done: break
        time.sleep(5)
    handle.close()


if __name__ == '__main__': main()
