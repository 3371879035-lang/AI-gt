"""Finite frozen-batch executor. Hypotheses always come from Codex review."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,subprocess,time
import psutil
from research_policy import capacity

ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'
def now():return datetime.now(timezone.utc).isoformat()
def read(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:return default
def put(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def identity(pid):
    p=psutil.Process(pid)
    return dict(pid=pid,create_time=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def alive(record):
    if not record:return False
    try:
        actual=identity(record['pid'])
        return abs(actual['create_time']-record['create_time'])<.5 and actual['exe'].casefold()==PYTHON.casefold() and \
            actual['exe'].casefold()==record['exe'].casefold() and actual['cmdline']==record['cmdline']
    except (psutil.Error,KeyError,TypeError):return False
def validate_job(job):
    if Path(job['root']).resolve()!=ROOT:raise ValueError('Foreign root')
    source=Path(job['source_directory']).resolve()
    if not source.is_relative_to(ROOT/'snapshots'):raise ValueError('Foreign unfrozen worker')
    for filename,h in job['source_files'].items():
        target=(source/filename).resolve()
        if not target.is_relative_to(source) or sha(target)!=h:raise ValueError('Frozen source changed/escaped')
    if sha(job['proposal_path'])!=job['proposal_sha256']:raise ValueError('Proposal changed')
    proposal=read(job['proposal_path'])
    if proposal['status']!='ROOT_APPROVED_FROZEN_BATCH':raise ValueError('Root engineering gate absent')
    if job['source_hash']!=proposal['source_hash']:raise ValueError('Wrong root-reviewed snapshot')
    if 'job_seed' in proposal and job.get('seed')!=proposal['job_seed']:raise ValueError('Wrong proposal job seed')
    return source/job.get('entrypoint','experiment_worker.py')

def model_selected_queue(queue,states):
    """A model-written policy selects complete families; executor admits resources."""
    settings=read(ROOT/'SETTINGS.json')
    from dream_runtime.parallel_next.runtime_gate import validate, external_pending
    gate=validate(ROOT)
    from dream_runtime.parallel_next.adapter_v2 import Adapter
    policy=ROOT/gate['policy_path']
    adapter=Adapter(ROOT,policy,gate['source_files'][gate['policy_path']])
    prior=read(adapter.state_path,{})
    attempts=sum(len(r.get('action',{}).get('select',[])) for r in prior.get('trace',[]))
    response=adapter.tick(states,max(0,settings.get('model_family_attempt_cap',12)-attempts),
                          external_pending_families=external_pending(ROOT))
    put(ROOT/'runtime/MODEL_DISPATCH.json',dict(time=now(),**response))
    allowed=set(response['job_ids'])
    return [job for job in queue if job['job_id'] in allowed],response
def actual_arm_state(folder,record,queued=False):
    """Engineering completion is distinct from a source-bound root review."""
    completed=read(folder/'ACTUAL_REPORT.json')
    error=read(folder/'ERROR.json')
    process_alive=alive(record)
    review_path=ROOT/'reviews'/('D1_'+folder.name+'_ROOT_REVIEW.json')
    review=read(review_path)
    review_matches=bool(completed and review and review.get('actual_report_sha256')==sha(folder/'ACTUAL_REPORT.json'))
    return dict(status='completed' if completed else 'engineering_invalid' if error else 'running' if process_alive else 'queued' if queued else 'attention',
        completion_scope='internal_selection_refit_engineering_only',
        process_verified_alive=process_alive,live=read(folder/'LIVE.json') if process_alive else None,
        selected_settings=None if completed is None else completed['selected_settings'],
        outer_labels_scored=None if completed is None else completed.get('outer_scored'),
        root_review_pending=bool(completed and not review_matches),
        root_review_path=str(review_path) if review_matches else None,
        error=None if error is None else error.get('error'))

def snapshot():
    jobs=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]
    states={j['job_id']:read(ROOT/'status'/(j['job_id']+'.json'),dict(status='queued')) for j in jobs}
    reviewed=set(read(ROOT/'reviewed_jobs.json',[]))
    results=[p.stem for p in (ROOT/'results').glob('*.json')]
    builders=[]
    for path in (ROOT/'runtime').glob('teacher_*_process.json'):
        record=read(path)
        stage=record['stage'];store=ROOT/'service_objective'
        report=read(store/('TEACHER_BUILD_REPORT_'+stage+'.json'))
        completed=len(list((store/'teachers/dev0'/stage).glob('*/*/MEMBER_REPORT.json')))
        builders.append(dict(stage=stage,process_verified_alive=alive(record),pid=record['pid'],source_hash=record['source_hash'],
             members_saved_here=completed,benchmark_members_reused=2 if stage=='selection' else 0,
             all_stage_members_complete=report is not None,stage_report=None if report is None else report['status']))
    actual=read(ROOT/'service_objective/ACTUAL_ENGINEERING_REPORT.json')
    actual_process=read(ROOT/'runtime/service_actual_process.json')
    actual_v2_review=read(ROOT/'reviews/SERVICE_OBJECTIVE_ROOT_V2_REVIEW.json')
    actual_v2_process=read(ROOT/'runtime/service_actual_v2_process.json')
    d1_dispatch=read(ROOT/'model_execution/ACTUAL_DISPATCH_STATE.json')
    d1_arms={}
    if d1_dispatch is not None:
        names=set(d1_dispatch.get('queued',[]))|set(d1_dispatch.get('active',{}))|set(d1_dispatch.get('finished',{}))
        for arm in sorted(names):
            folder=ROOT/'model_execution/actual_d1'/arm
            record=read(folder/'PROCESS.json') or d1_dispatch.get('active',{}).get(arm)
            d1_arms[arm]=actual_arm_state(folder,record,arm in d1_dispatch.get('queued',[]))
    d1_live=None if d1_dispatch is None else dict(controller_alive=alive(read(ROOT/'model_execution/ACTUAL_CONTROLLER.json')),
        arms=d1_arms,queued=d1_dispatch.get('queued',[]),counts={s:sum(a['status']==s for a in d1_arms.values()) for s in ('running','queued','completed','engineering_invalid','attention')},
        model_selected_protocol_sha256=d1_dispatch['model_decision_protocol_sha256'],
        completion_scope='internal_selection_refit_engineering_only',
        formal_outer_jobs=False,actual_training_started=True,scientific_benefit_established=False)
    settings=read(ROOT/'SETTINGS.json')
    live=dict(time=now(),available_gib=psutil.virtual_memory().available/2**30,
        used_cpu_cores=psutil.cpu_percent(.2)*(psutil.cpu_count() or 1)/100,
        logical_cores=psutil.cpu_count() or 1,memory_reserve_gib=settings['memory_reserve_gb'],
        cpu_reserve_cores=settings['cpu_reserve_cores'],threads_per_worker=1,foreign_processes_untouched=True)
    result=dict(time=now(),root=str(ROOT),controller_alive=alive(read(ROOT/'runtime/controller.json')),
        controller_scope='formal_frozen_queue; actual model-selected D1 has its own controller below',
        counts={s:sum(x['status']==s for x in states.values()) for s in ['queued','running','completed','failed','cancelled']},
        active=[dict(job_id=k,**s,process_verified_alive=alive(s)) for k,s in states.items() if s['status']=='running'],
        unreviewed_results=sorted(set(results)-reviewed),resources=live,teacher_construction=builders,
        serving_objective_engineering=None if actual is None else dict(status=actual['status'],
            process_verified_alive=alive(actual_process),completed_arms=list(actual['arms']),
            outer_labels_scored=actual['outer_labels_scored'],benefit_established=actual['benefit_established']),
        serving_objective_v2=None if actual_v2_review is None else dict(status=actual_v2_review['status'],
            process_verified_alive=alive(actual_v2_process),root_review_path=str(ROOT/'reviews/SERVICE_OBJECTIVE_ROOT_V2_REVIEW.json'),
            outer_labels_scored=False,benefit_established=False),
        model_dispatch=read(ROOT/'runtime/MODEL_DISPATCH.json'),
        model_implementation=read(ROOT/'model_execution/ENGINEERING_REPORT.json'),
        model_implementation_is_historical_64X_gate=True,
        model_selected_actual=d1_live,
        new_hypotheses_generated_by_executor=False,official_scores_used_for_training=False)
    put(ROOT/'SNAPSHOT.json',result);return result
def run_batch():
    from dream_runtime.parallel_next.runtime_gate import validate
    validate(ROOT)
    if alive(read(ROOT/'runtime/controller.json')):raise RuntimeError('Verified owned controller already live')
    lock=ROOT/'runtime/controller.lock'
    if lock.exists():
        existing=read(lock)
        if existing is None or alive(existing):raise RuntimeError('Live or indeterminate own lock')
        lock.unlink()
    with lock.open('x',encoding='utf-8') as handle:json.dump(identity(os.getpid()),handle)
    own=identity(os.getpid());own['started_at']=now();put(ROOT/'runtime/controller.json',own)
    active={};children={}
    try:
        for path in (ROOT/'status').glob('*.json'):
            state=read(path)
            if state['status']=='running':
                if alive(state):active[path.stem]=state
                else:
                    ok=(ROOT/'artifacts'/path.stem/'DONE.json').exists()
                    put(path,{**state,'status':'completed' if ok else 'failed','reason':'recovered absent owned worker'})
        while True:
            for key,state in list(active.items()):
                if alive(state):continue
                ok=(ROOT/'artifacts'/key/'DONE.json').exists()
                put(ROOT/'status'/(key+'.json'),{**state,'status':'completed' if ok else 'failed','finished_at':now()})
                child=children.pop(key,None)
                if child is not None:child.wait(timeout=1)
                del active[key]
            queue=[read(p) for p in sorted((ROOT/'jobs').glob('*.json')) if not (ROOT/'status'/p.name).exists()]
            if (ROOT/'STOP_NEW_STARTS').exists():
                for job in queue:put(ROOT/'status'/(job['job_id']+'.json'),dict(status='cancelled',reason='owned stop request'))
                queue=[]
            if not queue and not active:
                put(ROOT/'runtime/BATCH_FINISHED.json',dict(time=now(),reason='all frozen jobs drained; wait for Codex causal review'))
                break
            states={p.stem:read(p) for p in (ROOT/'status').glob('*.json')}
            chosen,decision=model_selected_queue(queue,states)
            if not chosen and not active:
                put(ROOT/'runtime/BATCH_FINISHED.json',dict(time=now(),reason=decision['status'],
                    pending_frozen_jobs=len(queue),model_policy_not_overridden=True))
                break
            available=psutil.virtual_memory().available/2**30
            cores=psutil.cpu_count() or 1;usage=psutil.cpu_percent(.3)*cores/100
            future=0.
            for state in active.values():
                try:future+=max(0.,state['memory_estimate_gib']-psutil.Process(state['pid']).memory_info().rss/2**30)
                except psutil.Error:pass
            settings=read(ROOT/'SETTINGS.json')
            resources=dict(time=now(),available_gib=available,used_cpu_cores=usage,logical_cores=cores,
                memory_reserve_gib=settings['memory_reserve_gb'],cpu_reserve_cores=settings['cpu_reserve_cores'],reserved_future_gib=future,threads_per_worker=1,
                foreign_processes_untouched=True)
            put(ROOT/'runtime/resources.json',resources)
            projected=available-future
            for job in sorted(chosen,key=lambda j:j['job_id']):
                estimate=float(job.get('memory_estimate_gib',1.4))
                if capacity(min(projected,psutil.virtual_memory().available/2**30-future),usage,cores,0,estimate,
                    memory_reserve=settings['memory_reserve_gb'],cpu_reserve=settings['cpu_reserve_cores'])<=0:continue
                worker=validate_job(job)
                cmd=[PYTHON,'-X','utf8','-B',str(worker),'--job',str(ROOT/'jobs'/(job['job_id']+'.json'))]
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
                with (ROOT/'logs'/(job['job_id']+'.log')).open('ab') as log:
                    process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                state=dict(status='running',**identity(process.pid),started_at=now(),memory_estimate_gib=estimate)
                if state['cmdline']!=cmd:raise ValueError('Unexpected owned worker identity')
                active[job['job_id']]=state;children[job['job_id']]=process
                put(ROOT/'status'/(job['job_id']+'.json'),state)
                projected-=estimate;usage+=1
            put(ROOT/'runtime/EXECUTOR_STATE.json',dict(time=now(),active=len(active),pending=len(queue),
                state='training' if active else 'resource_wait',automatic_hypothesis_generation=False))
            time.sleep(10)
    finally:
        if lock.exists() and read(lock,{}).get('pid')==os.getpid():lock.unlink()
def launch():
    from dream_runtime.parallel_next.runtime_gate import validate
    validate(ROOT)
    if alive(read(ROOT/'runtime/controller.json')):return dict(status='already_running_no_duplicate')
    cmd=[PYTHON,'-X','utf8','-B',str(ROOT/'runner.py'),'run_batch']
    with (ROOT/'logs/controller.log').open('ab') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return dict(status='launched',**identity(p.pid))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['snapshot','run_batch','launch']);args=parser.parse_args()
    if args.action=='run_batch':run_batch()
    else:print(json.dumps(snapshot() if args.action=='snapshot' else launch(),ensure_ascii=False,indent=2))
