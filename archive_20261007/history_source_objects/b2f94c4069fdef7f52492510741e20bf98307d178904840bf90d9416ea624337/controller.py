"""Three source-fixed diagnostic jobs, no novel search/policy or optimizer."""
from pathlib import Path
from datetime import datetime
import argparse,hashlib,subprocess,time,traceback
import psutil
from resource_gate import identity,alive,read,save,start_lock,resource_snapshot,lock_status
from external_metric import validate_batch
PYTHON=r'D:\python\python.exe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(v,msg):
    if not v:raise ValueError(msg)
def verify(s):
    require(s['scope']=='own_inner_only_fixed_geometry_response_diagnostic' and len(s['plans'])==3,'Fixed three-fold diagnostic only')
    for n,h in s['sources'].items():require(sha(Path(s['snapshot'])/n)==h,'Frozen source '+n)
    require(sha(s['historical_priority_path'])==s['historical_priority_sha256'],'Actual source-bound historical priority')
    require(s['encoder_optimizer_updates']==0 and s['response_optimizer_updates']==0,'No model optimizer in diagnostic')
def write_live(root,active,state):
    save(root/'LIVE.json',dict(registry_owner=str(root.resolve()),running={k:v['identity'] for k,v in active.items()},completed=sum(v['status']=='completed' for v in state['jobs'].values()),queued=sum(v['status']=='queued' for v in state['jobs'].values()),local_limit=3,global_task_limit=14,worker_threads=1,no_other_LIVE_modified=True))
def stop_own(active,state):
    for jid,v in list(active.items()):
        if alive(v['identity']):psutil.Process(v['identity']['pid']).terminate()
        try:v['process'].wait(timeout=10)
        except subprocess.TimeoutExpired:
            if alive(v['identity']):psutil.Process(v['identity']['pid']).kill()
            v['process'].wait(timeout=10)
        v['log'].close();state['jobs'][jid]['status']='deadline_interrupted';state['events'].append(dict(event='authorized_exact_own_stop',job=jid,identity=v['identity'],partial_artifacts_retained=True));active.pop(jid)
def run(directory):
    root=Path(directory);owner=identity();save(root/'DRIVER_START_ATTEMPT.json',owner)
    s=read(root/'SESSION.json');state=read(root/'STATE.json');verify(s)
    require(not(root/'COMPLETED.json').exists() and not(root/'METRIC_REVIEW.json').exists(),'Completed finite diagnostic must not restart')
    if(root/'DRIVER.json').exists():require(not alive(read(root/'DRIVER.json')),'Exact own driver already alive')
    require(all(r['status']=='queued' for r in state['jobs'].values()),'No automatic interrupted job recovery')
    save(root/'DRIVER.json',owner);active={};deadline=datetime.fromisoformat(s['deadline_utc']).timestamp()
    try:
        while True:
            for jid,v in list(active.items()):
                if v['process'].poll() is None:continue
                v['log'].close();active.pop(jid);require(v['process'].returncode==0 and(v['out']/'RESULT.json').exists(),'Actual diagnostic worker failed '+jid)
                state['jobs'][jid]['status']='completed';state['events'].append(dict(event='actual_response_pair_completed',job=jid,RESULT_sha256=sha(v['out']/'RESULT.json'),metric_truth_not_opened=True));save(root/'STATE.json',state)
            stopping=(root/'STOP').exists() or time.time()>=deadline
            queued=[jid for jid in s['priority_order'] if state['jobs'][jid]['status']=='queued']
            while queued and not stopping and len(active)<s['max_workers']:
                with start_lock(owner) as acquired:
                    if not acquired:break
                    resources=resource_snapshot(paths=[Path(p) for p in s['resource_states']],limit=14,cpu_limit=92.,free_min=3.)
                    if not resources['start_allowed']:break
                    if(root/'STOP').exists() or time.time()>=deadline:stopping=True;break
                    jid=queued.pop(0);job_path=state['jobs'][jid]['job'];require(sha(job_path)==state['jobs'][jid]['job_sha256'],'Queued fixed job hash');j=read(job_path);out=Path(j['out']);require(not out.exists(),'Never overwrite an actual response directory')
                    log=root/'logs'/(jid+'.log');log.parent.mkdir(exist_ok=True);f=log.open('w',encoding='utf-8')
                    p=subprocess.Popen([PYTHON,'-X','utf8','-B',str(Path(s['snapshot'])/'worker.py'),'--job',job_path],cwd=s['snapshot'],stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                    child=psutil.Process(p.pid);created=child.create_time();record=dict(pid=p.pid,created=created,exe=child.exe(),cmdline=child.cmdline());active[jid]=dict(process=p,log=f,out=out,identity=record);state['jobs'][jid].update(status='running',identity=record)
                    state['events'].append(dict(event='actual_fixed_response_started',job=jid,identity=record,historical_priority_sha256=s['historical_priority_sha256'],source_geometry_RESULT_sha256=j['geometry']['source_RESULT_sha256'],unknown_decoder_gain_not_fabricated=True,resources=resources));save(root/'STATE.json',state);write_live(root,active,state)
                stopping=(root/'STOP').exists() or time.time()>=deadline
            if stopping and active:stop_own(active,state)
            save(root/'STATE.json',state);write_live(root,active,state)
            if not active and(stopping or not queued):break
            time.sleep(.5)
        completed=sum(v['status']=='completed' for v in state['jobs'].values())
        if completed==3:
            _,gate=validate_batch(s);gate['SESSION_sha256']=sha(root/'SESSION.json');save(root/'CONTROLLER_BATCH_GATE.json',gate)
            p=subprocess.run([PYTHON,'-X','utf8','-B',str(Path(s['snapshot'])/'external_metric.py'),'--session',str(root/'SESSION.json')],capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            require(p.returncode==0 and(root/'METRIC_REVIEW.json').exists(),'Independent gated metric process failed '+p.stderr[-3000:])
            save(root/'COMPLETED.json',dict(completed_jobs=3,source_hashes=s['sources'],all_three_before_metric=True,encoder_optimizer_updates=0,response_optimizer_updates=0,historical_priority_sha256=s['historical_priority_sha256'],new_DreamRSI_policy=False,priority_order_not_policy_uplift=True,metric_sha256=sha(root/'METRIC_REVIEW.json')))
        else:save(root/'INCOMPLETE.json',dict(completed_jobs=completed,authorized_STOP_or_deadline=stopping,metric_truth_not_opened=True,not_a_model_negative_result=True))
    except Exception:save(root/'FAILED.json',dict(traceback=traceback.format_exc(),owned_active={k:v['identity'] for k,v in active.items()}));raise
def snapshot(directory):
    root=Path(directory);v={n:read(root/n) for n in ('LIVE.json','COMPLETED.json','INCOMPLETE.json','FAILED.json') if(root/n).exists()}
    if(root/'DRIVER.json').exists():d=read(root/'DRIVER.json');v['driver']=dict(identity=d,alive=alive(d))
    v['shared_start_lock']=lock_status();import json;print(json.dumps(v,ensure_ascii=False,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['run','snapshot']);a.add_argument('--run-dir',required=True);v=a.parse_args();run(v.run_dir) if v.action=='run' else snapshot(v.run_dir)
