"""Finite resource-gated blind refit dispatcher, separate from training search.

Consumes an already frozen plan. Metric truth is only opened by the independent
verification process after every blind artifact passes its gate. Own PID records
are the sole source of process inspection; other AI tasks are never inspected.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,subprocess,time,traceback
from pathlib import Path
from datetime import datetime,timezone
import psutil
ROOT=Path(__file__).resolve().parent
OVERNIGHT=ROOT.parent
PYTHON=Path('D:/python/python.exe')
OTHER_OWN=[(OVERNIGHT/'orchestration/deep_run',11),(OVERNIGHT/'orchestration/deep_v2_run',11),
           (OVERNIGHT/'history_crossfit',1),(OVERNIGHT/'history_crossfit_repair',1),
           (OVERNIGHT/'baseline_recovery/matched_control',2)]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for attempt in range(6):
        try:os.replace(t,p);return
        except PermissionError:
            if attempt==5:raise
            time.sleep(.05)
def identity(pid):
    p=psutil.Process(pid);return dict(pid=pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def alive(i):
    try:
        p=psutil.Process(i['pid'])
        if abs(p.create_time()-i['created'])>.001:return False
        return p.exe().casefold()==i['exe'].casefold() and p.cmdline()==i['cmdline']
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False
def other_own_workers():
    n=0
    for folder,bound in OTHER_OWN:
        if not (folder/'DRIVER.json').exists() or not alive(read(folder/'DRIVER.json')):continue
        if (folder/'COMPLETED.json').exists():continue
        live=read(folder/'LIVE.json') if (folder/'LIVE.json').exists() else {}
        count=None
        for k in ('running','active_workers','active'):
            v=live.get(k)
            if isinstance(v,(dict,list)):count=len(v);break
            if isinstance(v,int):count=v;break
        n+=max(0,min(bound,count if count is not None else bound))
    return n
def validate_result(job,result):
    r=read(result);assert r['config']==job['config'] and r['steps']==job['target_steps']==r['completed_steps']
    assert r['data_sha256']==job['data_sha256'] and r['sources']==job['sources']
    assert r['outer_query_labels_physically_absent'] and r['save_load_exact']
    for filename,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
        assert sha(result.parent/filename)==r[key],filename
    return r
def plan(directory):
    f=read(directory/'OUTER_FREEZE.json');assert f['graph_steps_frozen_before_outer'] and not f['outer_reward']
    assert sha(f['pipeline_source'])==f['pipeline_source_sha256'] and sha(f['worker_session'])==f['worker_session_sha256']
    s=read(f['worker_session']);worker=Path(s['snapshot'])/'worker.py'
    for name,h in f['source_hashes'].items():assert sha(Path(s['snapshot'])/name)==h
    packets={}
    for job in f['jobs']:
        packet=directory/'jobs'/(job['id']+'.json');assert read(packet)==job and sha(job['data'])==job['data_sha256']
        packets[job['id']]=dict(path=str(packet),sha256=sha(packet))
    return f,worker,packets
def run(directory,max_workers):
    directory=directory.resolve();f,worker,packets=plan(directory)
    if (directory/'COMPLETED.json').exists():return read(directory/'COMPLETED.json')
    old=read(directory/'DRIVER.json') if (directory/'DRIVER.json').exists() else None
    assert not old or not alive(old),'Own blind refit driver already running'
    if old:
        live=read(directory/'LIVE.json') if (directory/'LIVE.json').exists() else {}
        assert not any(alive(i) for i in live.get('running',{}).values()),'Recorded worker still running; inspect before recovery'
    write(directory/'DRIVER.json',identity(os.getpid()))
    receipt=dict(driver_source_sha256=sha(__file__),outer_freeze_sha256=sha(directory/'OUTER_FREEZE.json'),
                 packets=packets,max_workers=max_workers,total_own_worker_bound=14,CPU_start_maximum=92.,minimum_free_GiB=3.,
                 one_thread=True,priority='BelowNormal',blind_only=True)
    previous=read(directory/'RUN_PLAN.json') if (directory/'RUN_PLAN.json').exists() else None
    assert previous is None or previous==receipt,'Frozen dispatcher plan changed'
    write(directory/'RUN_PLAN.json',receipt)
    pending=[];done=[];active={}
    for job in f['jobs']:
        p=Path(job['out'])/'RESULT.json'
        if p.exists():validate_result(job,p);done.append(job['id'])
        else:
            assert not (p.parent/'FAILED.json').exists(),'Worker failure requires cause review, no automatic retry'
            pending.append(job)
    directory.joinpath('logs').mkdir(exist_ok=True)
    while pending or active:
        for jid,(proc,job,streams,ident) in list(active.items()):
            if proc.poll() is None:continue
            for stream in streams:stream.close()
            assert proc.returncode==0,'Blind worker failed '+jid
            validate_result(job,Path(job['out'])/'RESULT.json');done.append(jid);del active[jid]
        cpu=psutil.cpu_percent(interval=.2);free=psutil.virtual_memory().available/(1024**3);other=other_own_workers()
        if not (directory/'STOP_REQUESTED.json').exists() and pending and cpu<=92 and free>=3 and len(active)<max_workers and len(active)+other<14:
            job=pending.pop(0);jid=job['id'];p=packets[jid]
            assert sha(p['path'])==p['sha256'],'Frozen packet changed'
            streams=[(directory/'logs'/(jid+s)).open('a',encoding='utf-8') for s in ('.out.log','.err.log')]
            process=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(worker),'--job',p['path']],
                cwd=str(worker.parent),stdout=streams[0],stderr=streams[1],
                creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            ident=identity(process.pid);write(directory/'identities'/(jid+'.json'),ident)
            active[jid]=(process,job,streams,ident)
        write(directory/'LIVE.json',dict(at=datetime.now(timezone.utc).isoformat(),running={j:v[3] for j,v in active.items()},
            completed=done,queued=len(pending),cpu_percent=cpu,free_gb=free,other_own_workers=other))
        if (directory/'STOP_REQUESTED.json').exists() and not active:
            write(directory/'STOPPED.json',dict(completed=done,queued=len(pending),saved=True));return dict(stopped=True)
        if pending or active:time.sleep(2)
    # This independent process is the only metric reader, and runs only after all artifacts.
    proc=subprocess.run([str(PYTHON),'-X','utf8','-B',f['pipeline_source'],'review','--directory',str(directory)],
        capture_output=True,text=True,encoding='utf-8')
    write(directory/'METRIC_PROCESS_LOG.json',dict(returncode=proc.returncode,stdout=proc.stdout[-12000:],stderr=proc.stderr[-8000:]))
    assert proc.returncode==0,'Blind gate/independent metric process failed'
    result=dict(status='finite_blind_refits_and_independent_metrics_completed',jobs=len(done),
        outer_review_sha256=sha(directory/'OUTER_REVIEW.json'),training_source_hashes=f['source_hashes'],
        outer_feedback_to_training=False,root_scientific_review_pending=True)
    write(directory/'COMPLETED.json',result);return result
def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['run','snapshot']);p.add_argument('--directory',required=True);p.add_argument('--max-workers',type=int,default=2)
    a=p.parse_args();directory=Path(a.directory);assert 1<=a.max_workers<=2
    if a.command=='snapshot':
        print(json.dumps({k:read(directory/k) for k in ('DRIVER.json','LIVE.json','COMPLETED.json','DRIVER_FAILED.json') if (directory/k).exists()},ensure_ascii=False));return
    try:result=run(directory,a.max_workers)
    except Exception:
        current=read(directory/'DRIVER.json') if (directory/'DRIVER.json').exists() else None
        marker='DRIVER_FAILED.json' if current and current.get('pid')==os.getpid() else 'LAUNCH_REJECTED_'+str(os.getpid())+'.json'
        write(directory/marker,dict(traceback=traceback.format_exc(),source_sha256=sha(__file__)));raise
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
