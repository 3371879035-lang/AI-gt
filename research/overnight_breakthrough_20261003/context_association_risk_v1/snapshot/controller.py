"""Three new margin chains; actual completed ordinary controls are reused."""
from pathlib import Path
from datetime import datetime
import argparse,hashlib,json,os,subprocess,time,traceback
import numpy as np
import psutil
from resource_gate import start_lock,resource_snapshot,identity,alive,save,read,lock_status,recorded_workers
from policy import decide,priority,paired_band
PYTHON=r'D:\python\python.exe'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def verify(s):
    for name,h in s['sources'].items():require(sha(Path(s['snapshot'])/name)==h,'Frozen source changed '+name)
    for plan in s['plans'].values():
        require(sha(plan['blind_inner'])==plan['blind_inner_sha256'],'Frozen blindinnerdata')
        require(sha(plan['metric_truth'])==plan['metric_truth_sha256'],'Frozen metric-only innertruth')
def load_loss(path,h,ids=None):
    require(sha(path)==h,'Actual checkpoint loss changed');z=np.load(path,allow_pickle=False)
    require(ids is None or np.array_equal(z['query_ids'],ids),'Actual checkpoint pairedIDs')
    return z['normalized_loss'],z['query_ids']
def live(root,active,ready,completed,peak,resources=None,resource_alias=None):
    record=dict(running={sid:v['identity'] for sid,v in active.items()},ready=ready,completed_segments=completed,
                peak_parallel=peak,worker_threads=1,local_limit=3,global_task_limit=14,
                worker_query_truth_physically_absent=True,external_own_inner_metrics=True,resources=resources)
    record['registry_owner']=str(root.resolve())
    record['registry_schema']='context_association_risk_v1'
    save(root/'LIVE.json',record)
    if resource_alias is not None:save(Path(resource_alias),record)
def ingest(root,s,row,jp,out):
    job=read(jp);r=read(out/'RESULT.json');require(r['sources']==s['sources'] and r['config']==job['config'],'Actual worker source/graph')
    require(r['completed_steps']==job['target_steps'],'Actual completed rung')
    # A separate metric process has query labels. No worker/model/optimizer sees it.
    packet=root/'metric_jobs'/(job['id']+'.json');plan=s['plans'][job['fold']]
    save(packet,dict(scope='own_inner_only_external_metric',job=str(jp),truth=plan['metric_truth'],truth_sha256=plan['metric_truth_sha256'],
                     controls=s['historical_source_refs'][job['fold']],
                     ordinary_checkpoints=s['ordinary_actual_checkpoints'][job['fold']]))
    scored=subprocess.run([PYTHON,'-X','utf8','-B',str(Path(s['snapshot'])/'external_metric.py'),'--packet',str(packet)],
        capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    require(scored.returncode==0,'External metric gate failed '+scored.stderr[-3000:])
    m=read(out/'INNER_METRIC.json');loss,ids=load_loss(m['loss_path'],m['loss_sha256'])
    adjacent=priorbest=None
    if row.get('latest_loss_path'):
        previous,_=load_loss(row['latest_loss_path'],row['latest_loss_sha256'],ids)
        incumbent,_=load_loss(row['best_loss_path'],row['best_loss_sha256'],ids)
        adjacent=paired_band(loss,previous);priorbest=paired_band(loss,incumbent)
        require(abs(adjacent['gain']-(m['metrics']['score']-row['latest_metrics']['score']))<1e-10,'Pair gain units match actual metric')
        row['feedback'].append(dict(previous_steps=row['completed_steps'],completed_steps=r['completed_steps'],**adjacent,
                                    RESULT_sha256=sha(out/'RESULT.json'),INNER_METRIC_sha256=sha(out/'INNER_METRIC.json')))
    delta=r['completed_steps']-row['completed_steps'];elapsed=float(r.get('elapsed_seconds',1.))
    if delta>0 and row['completed_steps']>=0:row['seconds_per_step']=elapsed/delta
    row.update(status='ready',completed_steps=r['completed_steps'],checkpoint_path=r['checkpoint_path'],checkpoint_sha256=r['checkpoint_sha256'],
        last_result=str(out/'RESULT.json'),last_RESULT_sha256=sha(out/'RESULT.json'),latest_loss_path=m['loss_path'],latest_loss_sha256=m['loss_sha256'],
        latest_metrics=m['metrics'],matched_actual_controls=m['matched_actual_controls'],
        strongest_registered_own_inner_control=m['strongest_registered_own_inner_control'],
        last_adjacent=adjacent,last_vs_prior_incumbent=priorbest,new_points=row['new_points']+1)
    if row.get('best_metrics') is None or m['metrics']['score']>row['best_metrics']['score']:
        row.update(best_metrics=m['metrics'],best_steps=r['completed_steps'],best_source_result=str(out/'RESULT.json'),
                   best_source_RESULT_sha256=sha(out/'RESULT.json'),best_metric_receipt=str(out/'INNER_METRIC.json'),
                   best_metric_sha256=sha(out/'INNER_METRIC.json'),best_loss_path=m['loss_path'],best_loss_sha256=m['loss_sha256'],
                   best_matched_actual_controls=m['matched_actual_controls'])
    return dict(selection_prediction_branch='matched_correct_support',wrong_branch_metric_used_as_reward=False,
                ordinary_matched_checkpoint=m['ordinary_matched_checkpoint'],
                current_metrics=m['metrics'],adjacent=adjacent,vs_prior_best=priorbest,
                current_RESULT_sha256=sha(out/'RESULT.json'),best_steps=row['best_steps'],best_metric=row['best_metrics'])

def run(directory):
    root=Path(directory);s=read(root/'SESSION.json');state=read(root/'STATE.json');verify(s)
    require(not(root/'COMPLETED.json').exists(),'Finite phase completed; never restart')
    if (root/'DRIVER.json').exists():require(not alive(read(root/'DRIVER.json')),'Own unique driver already active')
    require(not any(row['status']=='running' for row in state['jobs'].values()),'Interrupted actual worker needs explicit reconciliation')
    alias=Path(s['resource_alias'])
    old=Path(s['original_alias_phase'])
    require(alias.resolve()==old.resolve()/'LIVE.json','Declared existing resource alias only')
    require((old/'COMPLETED.json').exists(),'Old alias owner must be normally completed')
    if (old/'DRIVER.json').exists():require(not alive(read(old/'DRIVER.json')),'Never overwrite active old alias owner')
    if alias.exists():
        previous=read(alias)
        require(previous.get('registry_owner') in (None,str(root.resolve())),'Resource alias has another new owner')
        require(not recorded_workers([alias]),'Resource alias has actual live workers; unknown identities fail closed')
        backup=root/'RESOURCE_ALIAS_BEFORE_CLAIM.json'
        require(not backup.exists(),'Alias claim evidence already exists; explicit reconciliation required')
        save(backup,dict(alias_path=str(alias),source_sha256=sha(alias),previous_record=previous,
                         old_owner_normally_completed=True,old_driver_alive=False))
    owner=identity();save(root/'DRIVER.json',owner);active={};peak=0
    deadline=datetime.fromisoformat(s['deadline_iso']).timestamp()
    try:
        while True:
            for sid,v in list(active.items()):
                if v['process'].poll() is None:continue
                v['log'].close();active.pop(sid)
                require(v['process'].returncode==0 and (v['out']/'RESULT.json').exists(),'Recorded worker failed '+sid)
                feedback=ingest(root,s,state['jobs'][v['family']],v['jobpath'],v['out'])
                state['completed_segments']+=1;state['events'].append(dict(event='actual_checkpoint_feedback',job=v['family'],segment=sid,**feedback));save(root/'STATE.json',state)
            stopping=(root/'STOP').exists() or time.time()>=deadline
            ready=[]
            for jid,row in state['jobs'].items():
                if row['status']!='ready':continue
                decision=decide(row,deadline-time.time());row['last_decision']=decision
                if stopping:decision=dict(action='stop',reason='authorized_deadline_or_STOP');row['last_decision']=decision
                if decision['action']=='stop':row['status']='stop';state['events'].append(dict(event='actual_scientific_stop',job=jid,decision=decision))
                else:ready.append((priority(row),jid,decision))
            ready.sort(reverse=True);resources=None
            # One shared fixed-path start transaction covers both sibling drivers.
            # Within it: own recorded identity count, CPU/RAM gate, process start,
            # and immediate LIVE identity write. No process enumeration is used.
            while not stopping and ready and len(active)<s['max_workers']:
                with start_lock(owner) as acquired:
                    if not acquired:break
                    resources=resource_snapshot(paths=[Path(p) for p in s['resource_states']],limit=s['global_task_limit'],cpu_limit=s['start_below_cpu_percent'],free_min=s['minimum_free_gb'])
                    if not resources['start_allowed']:break
                    stopping=(root/'STOP').exists() or time.time()>=deadline
                    if stopping:break
                    pr,jid,decision=ready.pop(0);row=state['jobs'][jid];target=decision['target_steps'];sid=jid+'__to'+str(target);out=root/'results'/sid
                    require(not out.exists(),'Never duplicate an actual result directory')
                    job=dict(row['base_job']);job.update(id=sid,job_id=sid,target_steps=target,parent_checkpoint=row.get('checkpoint_path'),
                        parent_checkpoint_sha256=row.get('checkpoint_sha256'),out=str(out))
                    require(not any('truth' in k or 'selection' in k for k in job),'Worker job cannot carry query truth')
                    jp=root/'jobs'/(sid+'.json');save(jp,job);logpath=root/'logs'/(sid+'.log');logpath.parent.mkdir(exist_ok=True);h=logpath.open('w',encoding='utf-8')
                    p=subprocess.Popen([PYTHON,'-X','utf8','-B',str(Path(s['snapshot'])/'worker.py'),'--job',str(jp)],
                        cwd=s['snapshot'],stdout=h,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                    ident=dict(pid=p.pid,created=psutil.Process(p.pid).create_time(),exe=psutil.Process(p.pid).exe(),cmdline=psutil.Process(p.pid).cmdline())
                    active[sid]=dict(process=p,log=h,family=jid,jobpath=jp,out=out,identity=ident);row.update(status='running',active_identity=ident,active_segment=sid)
                    state['events'].append(dict(event='actual_finite_hypothesis_started',job=jid,segment=sid,decision=decision,priority=list(pr),parent_checkpoint_sha256=row.get('checkpoint_sha256')))
                    peak=max(peak,len(active));save(root/'STATE.json',state);live(root,active,len(ready),state['completed_segments'],peak,resources,s['resource_alias'])
                stopping=(root/'STOP').exists() or time.time()>=deadline
            # Only our exact recorded workers are terminated at the explicit hard
            # deadline/STOP. Preserve partial artifacts/checkpoints as invalid,
            # never score or silently resume them as a completed scientific rung.
            if stopping and active:
                for sid,v in list(active.items()):
                    if alive(v['identity']):psutil.Process(v['identity']['pid']).terminate()
                    try:v['process'].wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        if alive(v['identity']):psutil.Process(v['identity']['pid']).kill()
                        v['process'].wait(timeout=10)
                    v['log'].close();row=state['jobs'][v['family']];row['status']='deadline_interrupted'
                    state['events'].append(dict(event='own_identity_worker_stopped_at_authorized_deadline',job=v['family'],segment=sid,
                        last_complete_checkpoint=row.get('checkpoint_sha256'),partial_artifacts_retained=True,partial_result_not_scored=True))
                    active.pop(sid)
            save(root/'STATE.json',state);live(root,active,len(ready),state['completed_segments'],peak,resources,s['resource_alias'])
            if not active and (stopping or not ready):break
            time.sleep(.5)
        save(root/'COMPLETED.json',dict(completed_segments=state['completed_segments'],
            counts={k:sum(r['status']==k for r in state['jobs'].values()) for k in sorted({r['status'] for r in state['jobs'].values()})},
            source_hashes=s['sources'],GPU_used=False,outer_or_official_reward=False,
            new_supervision_interventions=1,paired_risk_roles=2,new_experimental_configs=1,actual_new_chains=3,
            actual_historical_ordinary_chains_reused=3,old_ordinary_training_repeated=False,
            equal_actual_FLOPs_claimed=False,cap_extended=False))
    except Exception:
        save(root/'FAILED.json',dict(traceback=traceback.format_exc(),owned_active={sid:v['identity'] for sid,v in active.items()},training_not_restarted=True));raise

def snapshot(directory):
    root=Path(directory);value={n:read(root/n) for n in ('LIVE.json','COMPLETED.json','FAILED.json') if(root/n).exists()}
    if(root/'DRIVER.json').exists():d=read(root/'DRIVER.json');value['driver']=dict(identity=d,alive=alive(d))
    value['shared_start_lock']=lock_status();print(json.dumps(value,ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','snapshot'));p.add_argument('--run-dir',required=True);a=p.parse_args()
    run(a.run_dir) if a.action=='run' else snapshot(a.run_dir)
