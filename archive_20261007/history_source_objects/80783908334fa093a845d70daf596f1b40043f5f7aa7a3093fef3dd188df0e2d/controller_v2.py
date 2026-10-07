"""Four evidence-selected actual checkpoint continuations, bounded by11:00."""
from pathlib import Path
import os,argparse,json,time,hashlib,subprocess,traceback
from datetime import datetime,timezone
import numpy as np
import psutil
from policy_v2 import paired_band,decide,priority

PYTHON=r'D:\python\python.exe'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.partial')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for i in range(6):
        try:os.replace(t,p);return
        except PermissionError:
            if i==5:raise
            time.sleep(.05)
def identity(pid):
    p=psutil.Process(pid);return dict(pid=pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def alive(record):
    try:
        p=psutil.Process(record['pid'])
        if abs(p.create_time()-record['created'])>.001:return False
        return p.exe()==record['exe'] and p.cmdline()==record['cmdline']
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False
def verify(session):
    for name,h in session['v2_sources'].items():
        if sha(Path(session['v2_snapshot'])/name)!=h:raise ValueError('V2 source changed')
    for name,h in session['base_sources'].items():
        if sha(Path(session['base_snapshot'])/name)!=h:raise ValueError('Base frozen source changed')
def load_loss(path,h,expected_ids=None):
    if sha(path)!=h:raise ValueError('Actual checkpoint loss changed')
    z=np.load(path,allow_pickle=False)
    if expected_ids is not None and not np.array_equal(z['query_ids'],expected_ids):raise ValueError('Actual checkpoint loss IDs differ')
    return z['normalized_loss'],z['query_ids']
def ingest(row,jp,out,session):
    job=read(jp);r=read(out/'RESULT.json')
    if r['completed_steps']!=job['target_steps'] or r['sources']!=session['base_sources'] or r['v2_sources']!=session['v2_sources']:raise ValueError('Incomplete or changed actual result')
    for h,name in [('checkpoint_sha256','checkpoint.pkl'),('curves_sha256','CURVES.json'),('stage_events_sha256','STAGES.json'),('prediction_sha256','prediction.npz'),('model_sha256','model.pkl')]:
        if sha(out/name)!=r[h]:raise ValueError('Actual new artifact changed')
    newest,ids=load_loss(r['v2_latest_loss_path'],r['v2_latest_loss_sha256'])
    previous,_=load_loss(row['latest_loss_path'],row['latest_loss_sha256'],ids)
    incumbent,_=load_loss(row['incumbent_loss_path'],row['incumbent_loss_sha256'],ids)
    adjacent=paired_band(newest,previous);priorbest=paired_band(newest,incumbent)
    gain=float(r['latest_inner_score']-row['latest_score'])
    if abs(adjacent['gain']-gain)>1e-10:raise ValueError('Paired checkpoint gain does not reproduce score change')
    done=row['completed_steps'];row.update(completed_steps=r['completed_steps'],checkpoint_path=r['checkpoint_path'],checkpoint_sha256=r['checkpoint_sha256'],
        latest_loss_path=r['v2_latest_loss_path'],latest_loss_sha256=r['v2_latest_loss_sha256'],latest_score=r['latest_inner_score'],
        last_adjacent=adjacent,last_vs_prior_incumbent=priorbest,new_segments=row['new_segments']+1,
        last_result=str(out/'RESULT.json'),seconds_per_step=r['elapsed_seconds']/(r['completed_steps']-done),status='ready',
        selected_steps=r['selected_steps'],selected_score=r['inner_score'],curves=read(out/'CURVES.json'))
    row['feedback'].append(dict(previous_steps=done,new_steps=r['completed_steps'],**adjacent,actual_RESULT_sha256=sha(out/'RESULT.json')))
    if r['inner_score']>row['incumbent_score']:
        # The base worker's selected inference is its own-inner incumbent; future
        # confidence comparisons use that actual loss, never a parentT2 band.
        row.update(incumbent_score=r['inner_score'],incumbent_loss_path=r['inner_loss_path'],incumbent_loss_sha256=r['selection_loss_rows_sha256'])

def run(directory):
    root=Path(directory);session=read(root/'SESSION.json');state=read(root/'STATE.json');verify(session)
    if (root/'COMPLETED.json').exists():raise ValueError('Finite phase already completed')
    old=read(root/'DRIVER.json') if (root/'DRIVER.json').exists() else None
    if old and alive(old):raise ValueError('Unique own V2driver already active')
    if any(row['status']=='running' for row in state['jobs'].values()):raise ValueError('Interrupted worker needs identity/output reconciliation')
    write(root/'DRIVER.json',identity(os.getpid()));active={};peak=0;deadline=datetime.fromisoformat(session['deadline_iso']).timestamp()
    try:
        while True:
            for sid,(p,h,jid,jp,out,ident) in list(active.items()):
                if p.poll() is None:continue
                h.close();active.pop(sid)
                if p.returncode or not (out/'RESULT.json').exists():raise RuntimeError('V2 actual worker failed: '+sid)
                ingest(state['jobs'][jid],jp,out,session);state['completed_segments']+=1
                state['events'].append(dict(event='actual_inner_checkpoint_feedback',job=jid,segment=sid,
                    RESULT_sha256=sha(out/'RESULT.json'),adjacent=state['jobs'][jid]['last_adjacent'],
                    vs_prior_incumbent=state['jobs'][jid]['last_vs_prior_incumbent']))
                write(root/'STATE.json',state)
            stopping=(root/'STOP').exists() or time.time()>=deadline;ready=[]
            for jid,row in state['jobs'].items():
                if row['status']!='ready':continue
                decision=decide(row,deadline-time.time());row['last_decision']=decision
                if decision['action']=='stop':
                    row['status']='stop';state['events'].append(dict(event='actual_checkpoint_scientific_stop',job=jid,decision=decision))
                else:ready.append((priority(row),jid,decision))
            ready.sort(reverse=True);free=psutil.virtual_memory().available/2**30;cpu=psutil.cpu_percent(interval=.2)
            while not stopping and ready and len(active)<session['max_workers'] and free>=session['minimum_free_gb'] and cpu<=session['start_below_cpu_percent']:
                score,jid,decision=ready.pop(0);row=state['jobs'][jid];target=decision['target_steps'];sid=jid+'__v2_to'+str(target)
                out=root/'results'/sid
                if out.exists():raise ValueError('Never repeat a recorded actual segment')
                job=dict(row['base_job']);job.update(id=sid,job_id=sid,target_steps=target,
                    parent_checkpoint=row['checkpoint_path'],parent_checkpoint_sha256=row['checkpoint_sha256'],out=str(out),
                    v2_snapshot=session['v2_snapshot'],v2_sources=session['v2_sources'])
                jp=root/'jobs'/(sid+'.json');write(jp,job);log=root/'logs'/(sid+'.log');log.parent.mkdir(parents=True,exist_ok=True);h=log.open('w',encoding='utf-8')
                p=subprocess.Popen([PYTHON,'-X','utf8','-B',str(Path(session['v2_snapshot'])/'worker_v2.py'),'--job',str(jp)],
                    cwd=session['v2_snapshot'],stdout=h,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                ident=identity(p.pid);active[sid]=(p,h,jid,jp,out,ident);row.update(status='running',active_identity=ident,active_segment=sid)
                state['events'].append(dict(event='actual_continuation_started',job=jid,segment=sid,parent_checkpoint=row['checkpoint_path'],
                    parent_checkpoint_sha256=row['checkpoint_sha256'],decision=decision,priority=score))
                peak=max(peak,len(active));write(root/'STATE.json',state)
                free=psutil.virtual_memory().available/2**30;cpu=psutil.cpu_percent(interval=.2);stopping=(root/'STOP').exists() or time.time()>=deadline
            write(root/'LIVE.json',dict(running={sid:v[-1] for sid,v in active.items()},ready=len(ready),completed_segments=state['completed_segments'],
                cpu_percent=cpu,free_gb=free,peak_parallel=peak,deadline_iso=session['deadline_iso'],GPU_used=False,
                initial_jobs=4,possible_new_segments_maximum=20,allocation_feedback='Actual latest versus previous/committed incumbent losses; conditional CIs only'))
            write(root/'STATE.json',state)
            if not active and (stopping or not ready):break
            # At deadline stop launching and permit current bounded rung to save
            # its complete checkpoint; no unrelated PID is examined or terminated.
            time.sleep(.5)
        write(root/'COMPLETED.json',dict(completed_segments=state['completed_segments'],counts={s:sum(r['status']==s for r in state['jobs'].values()) for s in sorted({r['status'] for r in state['jobs'].values()})},
            source_version='actual_checkpoint_gain_v2',outer_or_official_reward=False,GPU_used=False))
    except Exception:
        write(root/'FAILED.json',dict(traceback=traceback.format_exc(),owned_active={sid:v[-1] for sid,v in active.items()}));raise
def snapshot(directory):
    root=Path(directory);r={n:read(root/n) for n in ('LIVE.json','COMPLETED.json','FAILED.json') if (root/n).exists()}
    if (root/'DRIVER.json').exists():d=read(root/'DRIVER.json');r['driver']=dict(identity=d,alive=alive(d))
    print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','snapshot'));p.add_argument('--run-dir',required=True);a=p.parse_args()
    run(a.run_dir) if a.action=='run' else snapshot(a.run_dir)
