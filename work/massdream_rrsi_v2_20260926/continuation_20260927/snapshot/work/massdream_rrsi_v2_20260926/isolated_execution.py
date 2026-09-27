"""Bounded subprocess runner for CPU experiments with durable per-job logs.

Timeouts are infrastructure outcomes, never assigned a numerical score. No
external model APIs, credentials or hidden test data are used.
"""
from __future__ import annotations
from pathlib import Path
import os,signal,subprocess,time,json
from datetime import datetime,timezone


def run_jobs(jobs,workdir,logdir,*,max_workers=2,timeout_seconds=600):
    if not 1<=max_workers<=4 or timeout_seconds<=0:raise ValueError('invalid CPU/time budget')
    jobs=list(jobs);ids=[j['id'] for j in jobs]
    if len(set(ids))!=len(ids) or any('/' in x or '..' in x for x in ids):raise ValueError('invalid job IDs')
    logdir=Path(logdir);logdir.mkdir(parents=True,exist_ok=True)
    for ident in ids:
        if (logdir/(ident+'.log')).exists():raise FileExistsError(ident)
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[key]='1'
    active={};results=[];pending=list(jobs);peak=0;t0=time.monotonic()
    def stamp():return datetime.now(timezone.utc).isoformat()
    try:
        while pending or active:
            while pending and len(active)<max_workers:
                j=pending.pop(0);fp=(logdir/(j['id']+'.log')).open('xb')
                started=stamp()
                proc=subprocess.Popen(j['argv'],cwd=str(workdir),env=env,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
                active[j['id']]=(proc,fp,time.monotonic(),started,j)
                peak=max(peak,len(active))
            for ident,(proc,fp,start,started,j) in list(active.items()):
                elapsed=time.monotonic()-start;rc=proc.poll();timed=False
                if rc is None and elapsed>timeout_seconds:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:rc=proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL);rc=proc.wait()
                    timed=True
                if rc is not None:
                    fp.close();r={'id':ident,'status':'timeout' if timed else 'completed' if rc==0 else 'failed',
                        'exit_code':rc,'seconds':elapsed,'started_at':started,'completed_at':stamp(),'pid':proc.pid,
                        'command':j['argv'],'log':str(logdir/(ident+'.log'))}
                    results.append(r);active.pop(ident)
                    (logdir/(ident+'.execution.json')).write_text(json.dumps(r,indent=2)+'\n')
            if active:time.sleep(.04)
    finally:
        for proc,fp,_,_,_ in active.values():
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            fp.close()
    report={'jobs':sorted(results,key=lambda r:r['id']),'peak_workers':peak,'wall_seconds':time.monotonic()-t0,
            'workers_limit':max_workers,'timeout_seconds':timeout_seconds,'thread_limit_per_process':1}
    (logdir/'EXECUTION.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
