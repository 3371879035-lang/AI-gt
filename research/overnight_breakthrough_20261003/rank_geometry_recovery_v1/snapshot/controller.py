"""Finite stateful research allocation; all checkpoint labels stay external."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,subprocess,time,traceback
import numpy as np
import psutil
from resource_gate import start_lock,resource_snapshot,identity,alive,save,read,lock_status,recorded_workers
from policy import decide,priority,paired_band,fit_feedback
PYTHON=r'D:\python\python.exe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def object_sha(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()
def verify(s):
    for name,h in s['sources'].items():require(sha(Path(s['snapshot'])/name)==h,'Frozen source changed '+name)
    selection=read(Path(s['snapshot'])/'HISTORY_POLICY_SELECTION.json')
    require(sha(Path(s['snapshot'])/'HISTORY_POLICY_SELECTION.json')==s['policy_selection_sha256'] and selection==s['policy_selection'],'Actual historical policy selection binding')
    require(selection['selected_rule']=='conditional_checkpoint' and selection['history_metric_input_count']==99,'Actual measured historical replay selection')
    for plan in s['plans'].values():
        require(sha(plan['metric_truth'])==plan['metric_truth_sha256'],'Separate metric-only own-inner identity')
        for p in plan['origin_packets'].values():require(sha(p['path'])==p['sha256'],'Physical origin packet identity')
def load_loss(path,h,ids=None):
    require(sha(path)==h,'Actual external checkpoint loss changed');z=np.load(path,allow_pickle=False)
    require(ids is None or np.array_equal(z['query_ids'],ids),'Actual paired checkpoint IDs');return z['normalized_loss'],z['query_ids']
def live(root,active,ready,completed,peak,resources=None,resource_alias=None):
    record=dict(running={sid:v['identity'] for sid,v in active.items()},ready=ready,completed_segments=completed,peak_parallel=peak,
        worker_threads=1,local_limit=14,global_task_limit=14,worker_query_truth_physically_absent=True,external_own_inner_metrics=True,
        resources=resources,registry_owner=str(root.resolve()),registry_schema='rank_geometry_recovery_v1',at=datetime.now(timezone.utc).isoformat())
    save(root/'LIVE.json',record)
    if resource_alias is not None:save(Path(resource_alias),record)
def ingest(root,s,row,jp,out):
    job=read(jp);r=read(out/'RESULT.json');require(r['sources']==s['sources'] and r['config']==job['config'],'Actual worker source/graph')
    require(r['completed_steps']==job['target_steps'],'Completed rung only')
    packet=root/'metric_jobs'/(job['id']+'.json');plan=s['plans'][job['fold']]
    save(packet,dict(scope='own_inner_only_external_metric',job=str(jp),truth=plan['metric_truth'],truth_sha256=plan['metric_truth_sha256'],controls=s['historical_source_refs'][job['fold']]))
    scored=subprocess.run([PYTHON,'-X','utf8','-B',str(Path(s['snapshot'])/'external_metric.py'),'--packet',str(packet)],capture_output=True,text=True,encoding='utf-8',
        creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    require(scored.returncode==0,'Independent external metric gate '+scored.stderr[-3000:])
    m=read(out/'INNER_METRIC.json');loss,ids=load_loss(m['loss_path'],m['loss_sha256']);adjacent=priorbest=None
    if row.get('latest_loss_path'):
        previous,_=load_loss(row['latest_loss_path'],row['latest_loss_sha256'],ids);incumbent,_=load_loss(row['best_loss_path'],row['best_loss_sha256'],ids)
        adjacent=paired_band(loss,previous);priorbest=paired_band(loss,incumbent)
        require(abs(adjacent['gain']-(m['metrics']['score']-row['latest_metrics']['score']))<1e-10,'Checkpoint gain matches score units')
        row['feedback'].append(dict(previous_steps=row['completed_steps'],completed_steps=r['completed_steps'],**adjacent,
            RESULT_path=str(out/'RESULT.json'),RESULT_sha256=sha(out/'RESULT.json'),INNER_METRIC_path=str(out/'INNER_METRIC.json'),INNER_METRIC_sha256=sha(out/'INNER_METRIC.json')))
    delta=r['completed_steps']-row['completed_steps'];elapsed=float(r.get('elapsed_seconds',1.))
    if delta>0 and row['completed_steps']>=0:row['seconds_per_step']=elapsed/delta
    row.update(status='ready',completed_steps=r['completed_steps'],checkpoint_path=r['checkpoint_path'],checkpoint_sha256=r['checkpoint_sha256'],
        last_result=str(out/'RESULT.json'),last_RESULT_sha256=sha(out/'RESULT.json'),latest_metric_receipt=str(out/'INNER_METRIC.json'),latest_metric_sha256=sha(out/'INNER_METRIC.json'),
        latest_loss_path=m['loss_path'],latest_loss_sha256=m['loss_sha256'],latest_metrics=m['metrics'],matched_actual_controls=m['matched_actual_controls'],
        strongest_registered_own_inner_control=m['strongest_registered_own_inner_control'],last_adjacent=adjacent,last_vs_prior_incumbent=priorbest,new_points=row['new_points']+1)
    if row.get('best_metrics') is None or m['metrics']['score']>row['best_metrics']['score']:
        row.update(best_metrics=m['metrics'],best_steps=r['completed_steps'],best_source_result=str(out/'RESULT.json'),best_source_RESULT_sha256=sha(out/'RESULT.json'),
            best_metric_receipt=str(out/'INNER_METRIC.json'),best_metric_sha256=sha(out/'INNER_METRIC.json'),best_loss_path=m['loss_path'],best_loss_sha256=m['loss_sha256'],best_matched_actual_controls=m['matched_actual_controls'])
    return dict(prediction_branch=m['prediction_branch'],FIT_risk_not_used_as_reward=True,current_metrics=m['metrics'],adjacent=adjacent,vs_prior_best=priorbest,
        current_RESULT_sha256=sha(out/'RESULT.json'),current_INNER_METRIC_sha256=sha(out/'INNER_METRIC.json'),best_steps=row['best_steps'],best_metric=row['best_metrics'])
def update_feedback(state,s):
    model=fit_feedback(state['jobs']);state['feedback_model']=model;state['feedback_model_sha256']=object_sha(model)
    state['feedback_policy_selection_sha256']=s['policy_selection_sha256']
    state['events'].append(dict(event='actual_own_inner_feedback_model_updated',feedback_model_sha256=state['feedback_model_sha256'],
        policy_selection_sha256=s['policy_selection_sha256'],actual_completed_points=state['completed_segments'],unknown_groups_have_prior_only=True,
        conditional_related_views_not_independent_trials=True))
def claim_alias(root,s):
    alias=Path(s['resource_alias']);old=Path(s['previous_alias_owner_phase'])
    require(alias.resolve()==Path(s['allowed_alias_path']).resolve() and old.name=='context_association_risk_v1','Declared own family alias only')
    require((old/'COMPLETED.json').exists() and sha(old/'COMPLETED.json')==s['previous_owner_completed_sha256'],'Actual previous owner normal completion')
    d=read(old/'DRIVER.json');require(sha(old/'DRIVER.json')==s['previous_owner_driver_sha256'] and not alive(d),'Previous exact recorded driver dead; unknown denied')
    if alias.exists():
        previous=read(alias);require(previous.get('registry_owner') in (None,str(old.resolve())),'Foreign resource alias owner denied')
        require(not recorded_workers([alias]),'Previous alias has live or unknown identities')
        backup=root/'RESOURCE_ALIAS_BEFORE_CLAIM.json';require(not backup.exists(),'Never overwrite prior alias claim evidence')
        save(backup,dict(alias_path=str(alias),source_sha256=sha(alias),previous_record=previous,previous_owner=str(old.resolve()),previous_driver_identity=d,normal_completion_verified=True))
def terminate_exact_own(active,state):
    for sid,v in list(active.items()):
        if alive(v['identity']):psutil.Process(v['identity']['pid']).terminate()
        try:v['process'].wait(timeout=10)
        except subprocess.TimeoutExpired:
            if alive(v['identity']):psutil.Process(v['identity']['pid']).kill()
            v['process'].wait(timeout=10)
        v['log'].close();row=state['jobs'][v['family']];row['status']='deadline_interrupted'
        state['events'].append(dict(event='exact_recorded_own_worker_stopped_at_authorized_deadline',job=v['family'],segment=sid,last_complete_checkpoint=row.get('checkpoint_sha256'),partial_artifacts_retained=True,partial_not_scored=True))
        active.pop(sid)
def run(directory):
    root=Path(directory);s=read(root/'SESSION.json');state=read(root/'STATE.json');verify(s)
    require(not(root/'COMPLETED.json').exists(),'Finite completed phase must not restart')
    if (root/'DRIVER.json').exists():require(not alive(read(root/'DRIVER.json')),'Actual own driver already alive')
    require(not any(r['status']=='running' for r in state['jobs'].values()),'Interrupted worker needs explicit root reconciliation')
    require(state['completed_segments']==0,'Unique first long launch; later interruption needs explicit root recovery')
    claim_alias(root,s);owner=identity();save(root/'DRIVER.json',owner);active={};peak=0;deadline=datetime.fromisoformat(s['deadline_iso']).timestamp()
    update_feedback(state,s);save(root/'STATE.json',state)
    try:
        while True:
            for sid,v in list(active.items()):
                if v['process'].poll() is None:continue
                v['log'].close();active.pop(sid)
                require(v['process'].returncode==0 and(v['out']/'RESULT.json').exists(),'Recorded own worker failed '+sid)
                feedback=ingest(root,s,state['jobs'][v['family']],v['jobpath'],v['out']);state['completed_segments']+=1
                state['events'].append(dict(event='actual_checkpoint_feedback',job=v['family'],segment=sid,**feedback));update_feedback(state,s);save(root/'STATE.json',state)
            stopping=(root/'STOP').exists() or time.time()>=deadline;ready=[]
            for jid,row in state['jobs'].items():
                if row['status']!='ready':continue
                decision=decide(row,deadline-time.time(),policy=s['policy_selection'])
                if stopping:decision=dict(action='stop',reason='authorized_deadline_or_STOP',learned_stop=False)
                row['last_decision']=decision
                if decision['action']=='stop':row['status']='stop';state['events'].append(dict(event='actual_finite_stop',job=jid,decision=decision,policy_selection_sha256=s['policy_selection_sha256']))
                else:ready.append((priority(row,feedback_model=state['feedback_model'],policy=s['policy_selection']),jid,decision))
            ready.sort(reverse=True);resources=None
            while not stopping and ready and len(active)<s['max_workers']:
                with start_lock(owner) as acquired:
                    if not acquired:break
                    resources=resource_snapshot(paths=[Path(p) for p in s['resource_states']],limit=s['global_task_limit'],cpu_limit=s['start_below_cpu_percent'],free_min=s['minimum_free_gb'])
                    if not resources['start_allowed']:break
                    if(root/'STOP').exists() or time.time()>=deadline:stopping=True;break
                    pr,jid,decision=ready.pop(0);row=state['jobs'][jid];target=decision['target_steps'];sid=jid+'__to'+str(target);out=root/'results'/sid
                    require(not out.exists(),'No duplicate actual result directory')
                    job=dict(row['base_job']);job.update(id=sid,job_id=sid,target_steps=target,parent_checkpoint=row.get('checkpoint_path'),parent_checkpoint_sha256=row.get('checkpoint_sha256'),out=str(out))
                    require(not any('truth' in k or 'selection' in k for k in job),'Worker physical blind schema')
                    jp=root/'jobs'/(sid+'.json');save(jp,job);logpath=root/'logs'/(sid+'.log');logpath.parent.mkdir(exist_ok=True);h=logpath.open('w',encoding='utf-8')
                    proc=subprocess.Popen([PYTHON,'-X','utf8','-B',str(Path(s['snapshot'])/'worker.py'),'--job',str(jp)],cwd=s['snapshot'],stdout=h,stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                    child=psutil.Process(proc.pid);created=child.create_time()
                    ident=dict(pid=proc.pid,created=created,exe=child.exe(),cmdline=child.cmdline());active[sid]=dict(process=proc,log=h,family=jid,jobpath=jp,out=out,identity=ident);row.update(status='running',active_identity=ident,active_segment=sid)
                    state['events'].append(dict(event='actual_geometry_rung_started',job=jid,segment=sid,decision=decision,priority=float(pr),
                        feedback_model_sha256=state['feedback_model_sha256'],policy_selection_sha256=s['policy_selection_sha256'],parent_checkpoint_sha256=row.get('checkpoint_sha256')))
                    peak=max(peak,len(active));save(root/'STATE.json',state);live(root,active,len(ready),state['completed_segments'],peak,resources,s['resource_alias'])
                stopping=(root/'STOP').exists() or time.time()>=deadline
            if stopping and active:terminate_exact_own(active,state)
            save(root/'STATE.json',state);live(root,active,len(ready),state['completed_segments'],peak,resources,s['resource_alias'])
            if not active and(stopping or not ready):break
            time.sleep(.5)
        save(root/'COMPLETED.json',dict(completed_segments=state['completed_segments'],counts={k:sum(r['status']==k for r in state['jobs'].values()) for k in sorted({r['status'] for r in state['jobs'].values()})},
            source_hashes=s['sources'],GPU_used=False,outer_or_official_reward=False,new_experimental_configs=6,actual_new_chains=18,
            history_policy_selection_sha256=s['policy_selection_sha256'],feedback_model_sha256=state['feedback_model_sha256'],cap_is_not_training_sufficiency_proof=True,old_controls_retrained=False))
    except Exception:
        save(root/'FAILED.json',dict(traceback=traceback.format_exc(),owned_active={sid:v['identity'] for sid,v in active.items()},training_not_restarted=True));raise
def snapshot(directory):
    root=Path(directory);value={n:read(root/n) for n in ('LIVE.json','COMPLETED.json','FAILED.json') if(root/n).exists()}
    if(root/'DRIVER.json').exists():d=read(root/'DRIVER.json');value['driver']=dict(identity=d,alive=alive(d))
    value['shared_start_lock']=lock_status();print(json.dumps(value,ensure_ascii=False,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=('run','snapshot'));a.add_argument('--run-dir',required=True);v=a.parse_args();run(v.run_dir) if v.action=='run' else snapshot(v.run_dir)
