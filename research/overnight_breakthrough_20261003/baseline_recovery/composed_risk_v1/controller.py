"""Finite INNER-only cache DAG with a short shared worker-start transaction."""
from pathlib import Path
import os,sys,argparse,time,subprocess,traceback
from common import read,save,sha,identity,alive,verify_sources,completed_job
import resource_gate as resources

def resolve_session(path):
    s=read(path);verify_sources(s)
    if s['schema']!='strict_W07_inner_nested_cache_v1' or s['required_job_count']!=378:raise ValueError('Wrong finite cache session')
    return s

def snapshot(path):
    s=resolve_session(path);root=Path(s['root']);completed=failed=0
    for jp in s['jobs']:
        j=read(jp);o=Path(j['out']);completed+=int((o/'RESULT.json').exists());failed+=int((o/'FAILED.json').exists())
    live=read(root/'LIVE.json') if (root/'LIVE.json').exists() else dict(running={})
    running={k:v for k,v in live.get('running',{}).items() if alive(v)}
    d=read(root/'DRIVER.json') if (root/'DRIVER.json').exists() else None
    return dict(status='READY' if (root/'READY.json').exists() else ('failed' if failed else ('finite_cache_active' if running else 'prepared_or_completed')),
        completed=completed,failed=failed,required=378,workers=len(running),queued=max(0,378-completed-failed-len(running)),
        driver_alive=alive(d) if d else False,driver=d,ready=(root/'READY.json').exists(),lock=resources.lock_status(),resource=resources.resource_snapshot())

def run(path):
    # Read only the supplied session path to locate the output identity receipt.
    # No capsule, source dependency or target is opened before this receipt.
    s=read(path);root=Path(s['root']);self_id=identity()
    # Before any capsule or target/model work, record this actual driver.
    old=read(root/'DRIVER.json') if (root/'DRIVER.json').exists() else None
    if old and alive(old):raise RuntimeError('Matching cache driver is already alive')
    if (root/'READY.json').exists():raise RuntimeError('Completed cache stage must not be repeated')
    save(root/'DRIVER.json',dict(**self_id,source=str(Path(__file__).resolve()),source_sha256=sha(__file__),started_epoch=time.time()))
    s=resolve_session(path)
    jobs={read(p)['id']:p for p in s['jobs']}
    active=read(root/'LIVE.json').get('running',{}) if (root/'LIVE.json').exists() else {}
    active={k:v for k,v in active.items() if alive(v)};children={};complete=set()
    try:
        while True:
            verify_sources(s)
            for jid,jp in jobs.items():
                j=read(jp);o=Path(j['out'])
                if (o/'FAILED.json').exists():raise RuntimeError('Failed cache job preserved '+jid)
                if (o/'RESULT.json').exists() and jid not in complete:
                    completed_job(jp,s);complete.add(jid)
            for jid,r in list(active.items()):
                if alive(r):continue
                p=children.pop(jid,None)
                if p:p.wait()
                active.pop(jid)
                if jid not in complete:raise RuntimeError('Recorded own worker ended without completed artifact '+jid)
            save(root/'LIVE.json',dict(running=active,completed=len(complete),required=378,queued=378-len(complete)-len(active),updated_epoch=time.time()))
            save(root/'STATE.json',dict(status='cache_active' if active else 'resource_gated',completed=sorted(complete),running=active,remaining=378-len(complete),updated_epoch=time.time()))
            if len(complete)==378:
                from assemble import assemble
                assemble(path);save(root/'COMPLETED.json',dict(status='completed',required=378,completed=378,source_hashes=s['sources'],ready_sha256=sha(root/'READY.json')));break
            stop=s.get('stop_at_epoch')
            if stop and time.time()>=stop:
                save(root/'STOPPED.json',dict(reason='authorised deadline; no new starts',completed=len(complete),running=active,partial_preserved=True));break
            pending=[v for k,v in jobs.items() if k not in complete and k not in active]
            for jp in pending:
                if len(active)>=s['resource']['max_local_workers']:break
                with resources.start_lock(self_id) as locked:
                    if not locked:break
                    state=resources.resource_snapshot(limit=14,cpu_limit=92.,free_min=3.)
                    if not state['start_allowed']:break
                    j=read(jp);o=Path(j['out']);o.mkdir(parents=True,exist_ok=True)
                    if (o/'RESULT.json').exists() or (o/'FAILED.json').exists():raise RuntimeError('Job state changed inside start transaction')
                    f=open(o/'worker.log','ab');e=open(o/'worker.stderr','ab')
                    try:
                        p=subprocess.Popen([s['python'],'-X','utf8','-B',str(Path(s['snapshot'])/'worker.py'),'--job',jp],stdout=f,stderr=e,
                            creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                    finally:f.close();e.close()
                    import psutil
                    q=psutil.Process(p.pid);r=dict(pid=q.pid,created=q.create_time(),exe=q.exe(),cmdline=q.cmdline())
                    if not resources.owned(r):raise RuntimeError('Spawned child identity outside this task')
                    active[j['id']]=r;children[j['id']]=p
                    save(root/'LIVE.json',dict(running=active,completed=len(complete),required=378,queued=378-len(complete)-len(active),updated_epoch=time.time()))
            time.sleep(2.)
    except Exception:
        save(root/'DRIVER_FAILED.json',dict(traceback=traceback.format_exc(),completed=len(complete),running=active,all_partial_preserved=True));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','snapshot']);p.add_argument('--session',required=True);a=p.parse_args()
    if a.action=='run':run(a.session)
    else:
        import json
        print(json.dumps(snapshot(a.session),ensure_ascii=False,indent=2))
