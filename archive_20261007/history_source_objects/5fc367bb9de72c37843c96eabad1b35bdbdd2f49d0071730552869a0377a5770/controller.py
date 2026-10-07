"""Finite 2-worker teacher -> inner selection -> frozen blind C063 control."""
from pathlib import Path
import os,argparse,time,subprocess,traceback
from datetime import datetime,timezone
import numpy as np
import psutil
from common import read,save,sha,verify_sources,identity,alive

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent if HERE.name=='snapshot' else HERE
PYTHON=r'D:\python\python.exe'

def result(jobpath):
    job=read(jobpath);p=Path(job['out'])/'RESULT.json'
    if not p.exists():return None
    r=read(p)
    if r['job_sha256']!=sha(jobpath):raise ValueError('Completed job metadata changed')
    for stem in ('weights','metadata','prediction','model','curves'):
        if stem+'_path' in r and sha(r[stem+'_path'])!=r[stem+'_sha256']:raise ValueError('Completed artifact changed: '+stem)
    return r

def build_inner_jobs(session):
    recipe=session['scientific_recipe'];jobs=[]
    for fold,plan in session['plans'].items():
        raws=[]
        for raw in plan['raw_plans']:
            z=np.load(raw['context'],allow_pickle=False)
            if sha(raw['context'])!=raw['context_sha256']:raise ValueError('Raw context changed')
            members=[];warm=None
            for member in recipe['members']:
                if 'rebuilt_job' in member:
                    jid=raw['members'][member['rebuilt_job']];jr=result(ROOT/'jobs'/(jid+'.json'))
                    if jr is None:raise ValueError('Incomplete member bank')
                    mz=np.load(jr['prediction_path'],allow_pickle=False)
                    if not np.array_equal(mz['query_ids'],z['query_ids']):raise ValueError('Member query order differs')
                    members.append(mz['prediction'])
                    if member['index']==6:warm=jr
                else:
                    seeds=[260927,260928,260931,260932,260933,260934]
                    members.append(z['canonical_expert_times'][seeds.index(member['seed'])])
            matrix=np.asarray(members,float);roles=recipe['roles']
            pred=.5*(.7*z['canonical_actual_baseline_time']+.3*matrix[roles['base6']].mean(0))+.5*matrix[roles['top16']].mean(0)
            raws.append(dict(raw=raw,z=z,time=pred,warm=warm))
        main=raws[0];a=main['z']['fit_ids'];coverage={str(v):0 for v in a}
        for r in raws[1:]:
            if set(r['z']['fit_ids'].tolist()) & set(r['z']['query_ids'].tolist()):raise ValueError('Calibration row leakage')
            if set(map(str,r['z']['fit_ids']))|set(map(str,r['z']['query_ids']))!=set(coverage):raise ValueError('Calibration scope differs')
            for v in r['z']['query_ids']:coverage[str(v)]+=1
        if set(coverage.values())!={1}:raise ValueError('Calibration incomplete')
        # Match the original KFold append order rather than sorted/aligned rows.
        shift=float(np.mean(np.concatenate([r['time']-r['z']['canonical_prediction'][:,1] for r in raws[1:]])))
        parent=np.column_stack([main['z']['canonical_prediction'][:,0],main['time']-shift])
        if not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Invalid inner W07 parent')
        original=np.load(plan['inner_data'],allow_pickle=False)
        if sha(plan['inner_data'])!=plan['inner_data_sha256'] or not np.array_equal(original['query_ids'],main['z']['query_ids']):raise ValueError('Inner metric scope changed')
        p=ROOT/'contexts'/(fold+'_inner_C063.npz');z=main['z']
        np.savez_compressed(p,fit_x=z['fit_x'],fit_y=z['fit_y'],fit_ids=z['fit_ids'],fit_idx=z['fit_idx'],
            query_x=z['query_x'],query_ids=z['query_ids'],names=z['names'],query_parent=parent,selection_y=original['selection_y'])
        jid=fold+'_C063_seed261001_inner';warm=main['warm'];jp=ROOT/'jobs'/(jid+'.json')
        save(jp,dict(id=jid,kind='head',stage='inner',fold=fold,session=str(ROOT/'SESSION.json'),out=str(ROOT/'artifacts'/jid),
            context=str(p),context_sha256=sha(p),warm_checkpoint=warm['weights_path'],warm_checkpoint_sha256=warm['weights_sha256'],
            warm_metadata=warm['metadata_path'],warm_metadata_sha256=warm['metadata_sha256']))
        save(ROOT/'assembled'/(fold+'_INNER_PARENT.json'),dict(calibration_shift=shift,calibration_truth_used=False,
            main_FIT_ids_sha256=sha(main['raw']['context']),calibration_contexts=[r['raw']['context_sha256'] for r in raws[1:]],
            parent_context_path=str(p),parent_context_sha256=sha(p),warm_member_index=6,original_warm_recipe_unchanged=True,
            full_FIT_OOF_parent_diagnostic_not_generated=True))
        jobs.append(str(jp))
    return jobs

def build_outer_jobs(session,inner_jobs):
    jobs=[]
    for jp in inner_jobs:
        selected=result(jp);fold=selected['fold'];plan=session['plans'][fold];warm=plan['outer_warm']
        fixed=selected['selected_settings'];frozen=dict(fold=fold,seed=261001,inner_job=str(jp),inner_RESULT_sha256=sha(Path(read(jp)['out'])/'RESULT.json'),
            selected_settings=fixed,source_hashes=session['sources'],inner_selection_finished=True,outer_truth_read=False)
        fp=ROOT/'frozen'/(fold+'.json');save(fp,frozen)
        jid=fold+'_C063_seed261001_outer';outjp=ROOT/'jobs'/(jid+'.json')
        save(outjp,dict(id=jid,kind='head',stage='outer',fold=fold,session=str(ROOT/'SESSION.json'),out=str(ROOT/'artifacts'/jid),
            context=plan['outer_context'],context_sha256=plan['outer_context_sha256'],selected_settings=fixed,
            frozen_selection_path=str(fp),frozen_selection_sha256=sha(fp),warm_checkpoint=warm['checkpoint_path'],
            warm_checkpoint_sha256=warm['checkpoint_sha256'],warm_metadata=warm['metadata_path'],warm_metadata_sha256=warm['metadata_sha256']))
        jobs.append(str(outjp))
    return jobs

def snapshot():
    session=read(ROOT/'SESSION.json');state=read(ROOT/'STATE.json');jobs=session['teacher_jobs']+state.get('inner_jobs',[])+state.get('outer_jobs',[])
    done=sum(result(j) is not None for j in jobs)
    failures=[j for j in jobs if (Path(read(j)['out'])/'FAILED.json').exists()]
    driver=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    report=dict(stage=state['stage'],jobs_known=len(jobs),jobs_completed=done,teacher_models_completed=sum(result(j) is not None for j in session['teacher_jobs']),
        workers_recorded=len(state.get('active',{})),failed_jobs=failures,driver=driver,driver_alive=alive(driver) if driver else False,
        complete=(ROOT/'COMPLETED.json').exists(),failed=(ROOT/'DRIVER_FAILED.json').exists(),long_training_started=bool(driver))
    print(report);return report

def run():
    session=read(ROOT/'SESSION.json');verify_sources(session)
    if (ROOT/'COMPLETED.json').exists():raise ValueError('Finite phase already complete')
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    save(ROOT/'DRIVER.json',identity());state=read(ROOT/'STATE.json');state['prepared_only']=False
    running={};handles={};deadline=datetime.fromisoformat(session['stop_at']);resources=session['resource']
    try:
        while True:
            # STOP/deadline prevent launching any new segment. Current bounded
            # jobs may finish and preserve their complete artifacts.
            stopping=(ROOT/'STOP').exists() or datetime.now(timezone.utc)>=deadline
            for jid,proc in list(running.items()):
                if proc.poll() is None:continue
                jp=state['active'][jid]['job'];handles.pop(jid).close();running.pop(jid);state['active'].pop(jid)
                if proc.returncode or result(jp) is None:raise RuntimeError('Finite worker failed: '+jid)
                if jid not in state['completed']:state['completed'].append(jid)
            jobs=session['teacher_jobs'] if state['stage']=='teachers' else state.get(state['stage']+'_jobs',[])
            pending=[j for j in jobs if result(j) is None and read(j)['id'] not in running]
            if not pending and not running:
                if stopping:state['stage']='stopped';save(ROOT/'STOPPED.json',dict(reason='Authorized stop; no new jobs launched'));break
                if state['stage']=='teachers':state['inner_jobs']=build_inner_jobs(session);state['stage']='inner';save(ROOT/'STATE.json',state);continue
                if state['stage']=='inner':state['outer_jobs']=build_outer_jobs(session,state['inner_jobs']);state['stage']='outer';save(ROOT/'STATE.json',state);continue
                if state['stage']=='outer':
                    save(ROOT/'STATE.json',state)
                    cmd=[PYTHON,'-X','utf8','-B',str(Path(session['snapshot'])/'metric.py')]
                    checked=subprocess.run(cmd,cwd=str(ROOT),check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
                    state['stage']='completed';save(ROOT/'COMPLETED.json',dict(teacher_jobs=len(session['teacher_jobs']),inner_jobs=3,outer_jobs=3,local_only=True));break
            free=psutil.virtual_memory().available/1024**3;cpu=psutil.cpu_percent(interval=.25)
            if not stopping and pending and free>=resources['free_ram_min_gb'] and cpu<=resources['cpu_start_max_percent'] and len(running)<resources['max_workers']:
                jp=pending[0];job=read(jp);out=Path(job['out']);out.mkdir(parents=True,exist_ok=True)
                if (out/'FAILED.json').exists():raise ValueError('Do not silently retry a failed job')
                log=(out/'worker.log').open('ab');cmd=[PYTHON,'-X','utf8','-B',str(Path(session['snapshot'])/'worker.py'),'--job',jp]
                p=subprocess.Popen(cmd,cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
                own=psutil.Process(p.pid);record=dict(pid=p.pid,created=own.create_time(),exe=own.exe(),cmdline=own.cmdline(),job=jp)
                running[job['id']]=p;handles[job['id']]=log;state['active'][job['id']]=record
            save(ROOT/'STATE.json',state);save(ROOT/'LIVE.json',dict(stage=state['stage'],completed=len(state['completed']),active=len(running),queued=len(pending),
                CPU_percent=cpu,free_RAM_GB=free,stopping=stopping));time.sleep(.5)
    except Exception:
        save(ROOT/'DRIVER_FAILED.json',dict(traceback=traceback.format_exc(),active=state.get('active',{})));raise
    finally:
        save(ROOT/'STATE.json',state)
        for h in handles.values():h.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','snapshot']);a=parser.parse_args()
    run() if a.action=='run' else snapshot()

