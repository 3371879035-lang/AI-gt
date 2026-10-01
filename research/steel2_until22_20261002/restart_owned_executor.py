"""Reload only this task's idle executor; never signal foreign processes."""
from pathlib import Path
from datetime import datetime, timezone
import json, os, subprocess, argparse, time
import psutil
ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'
def read(p): return json.loads(p.read_text('utf-8'))
def verify(identity):
    p=psutil.Process(identity['pid'])
    expected=[PYTHON,'-X','utf8','-B',str(ROOT/'runner.py'),'daemon']
    if abs(p.create_time()-identity['create_time'])>=.5 or p.exe().casefold()!=PYTHON.casefold() or p.cmdline()!=expected:
        raise RuntimeError('Executor identity mismatch; do not signal')
    return p
def stop():
    identity=read(ROOT/'controller.json');p=verify(identity)
    running=[s for f in (ROOT/'status').glob('*.json') if (s:=read(f)).get('status')=='running']
    if running: raise RuntimeError('Executor is not idle; postpone reload')
    foreign_before=[dict(pid=q.pid,create_time=q.create_time()) for q in psutil.process_iter() if q.pid not in (os.getpid(),p.pid) and q.name().lower().startswith('python')]
    # This verified daemon owns zero workers. No child or foreign process is signalled.
    p.terminate();p.wait(timeout=10)
    (ROOT/'EXECUTOR_RELOAD.json').write_text(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),old_identity=identity,
        signalled_only_pid=identity['pid'],active_workers=0,foreign_before=foreign_before,
        reason='Account for expected peak RSS before admitting workers, retaining 5 GB for other work'),ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps({'stopped_own_idle_executor':identity['pid'],'foreign_processes_signalled':0}))
def start():
    identity=read(ROOT/'controller.json')
    try:
        p=psutil.Process(identity['pid'])
        if abs(p.create_time()-identity['create_time'])<.5:
            raise RuntimeError('Previous executor still exists; no duplicate')
    except psutil.NoSuchProcess: pass
    if datetime.now(timezone.utc)>=datetime.fromisoformat(read(ROOT/'SETTINGS.json')['dispatch_deadline_utc']):
        raise RuntimeError('Expired authorization')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (ROOT/'logs'/('controller_'+stamp+'.stdout.log')).open('ab') as out, (ROOT/'logs'/('controller_'+stamp+'.stderr.log')).open('ab') as err:
        p=subprocess.Popen([PYTHON,'-X','utf8','-B',str(ROOT/'runner.py'),'daemon'],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    # Bounded startup verification, not training polling.
    time.sleep(1)
    identity=read(ROOT/'controller.json');verify(identity)
    if identity['pid']!=p.pid: raise RuntimeError('New identity not registered')
    record=read(ROOT/'EXECUTOR_RELOAD.json');record['new_identity']=identity
    record['foreign_still_running']=sum(psutil.pid_exists(q['pid']) and abs(psutil.Process(q['pid']).create_time()-q['create_time'])<.5 for q in record['foreign_before'])
    (ROOT/'EXECUTOR_RELOAD.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps({'new_owned_executor':p.pid,'foreign_processes_signalled':0}))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['stop','start'])
    {'stop':stop,'start':start}[parser.parse_args().action]()
