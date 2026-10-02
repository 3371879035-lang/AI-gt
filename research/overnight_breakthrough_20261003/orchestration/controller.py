"""Resumable CPU resource controller. Root launches this once after source gates.

Each actual result triggers decisions. A completed worker is never restarted at
zero; continuation requires its checkpoint. Failures remain evidence and are
not scientific negative results. This controller manages ONLY recorded own PIDs.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
import traceback
import numpy as np
import psutil
from policy import Policy,POLICIES,decide,priority,paired_noise,policy_dict

ROOT=Path(__file__).resolve().parent
PYTHON=Path('D:/python/python.exe')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for attempt in range(6):
        try:os.replace(temp,path);return
        except PermissionError:
            if attempt==5:raise
            time.sleep(.05)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(pid):
    p=psutil.Process(pid)
    return dict(pid=pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())


def alive(ident):
    try:
        p=psutil.Process(ident['pid'])
        if abs(p.create_time()-ident['created'])>.001:return False
        return p.exe().casefold()==ident['exe'].casefold() and p.cmdline()==ident['cmdline']
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def prepare(args):
    config=read(args.config);directory=Path(args.run_dir)
    if (directory/'SESSION.json').exists():raise FileExistsError('Already prepared; use snapshot/run')
    if not config.get('engineering_gate_passed'):raise ValueError('Need real engineering gate before prepare')
    worker=Path(config['worker']);session=read(config['worker_session'])
    sources=session['sources'];snapshot=Path(session['snapshot'])
    for name,digest in sources.items():
        if sha(snapshot/name)!=digest:raise ValueError('Worker frozen source differs')
    selected=read(ROOT/'POLICY_SELECTION.json') if (ROOT/'POLICY_SELECTION.json').exists() else {}
    policy=selected.get('deployed',policy_dict(POLICIES[1]))
    policy.update(config.get('policy_overrides',{}))
    if policy['cold_grace']<8192:raise ValueError('User deepening study requires >=8192 cold grace')
    states={}
    for base in config['jobs']:
        bid=base.get('id',base.get('job_id'));states[bid]=dict(base_job=base,status='queued',
            completed_steps=0,checkpoint_path=None,curves=[],elapsed_seconds=0.,rungs=config['rungs'],
            component=base['config'].get('mechanism',base['config'].get('method','unknown')),
            direction_metadata_only=base.get('direction_metadata_only',{}))
    write(directory/'SESSION.json',dict(created=timestamp(),config=config,worker_sha256=sha(worker),
        sources=sources,snapshot=str(snapshot),policy=policy,controller_sha256=sha(__file__),
        policy_source_sha256=sha(ROOT/'policy.py'),official_or_outer_reward=False,
        development_folds_reused=True,original_confirmation_used=False,
        complete_DreamRSI_or_RRSI=False,training_run_noise_calibrated=False))
    write(directory/'STATE.json',dict(jobs=states,events=[],completed_segments=0,started=timestamp()))


def noise_from_result(result,out):
    path=result.get('inner_loss_path')
    if not path:return None
    p=Path(path)
    if not p.is_absolute():p=out/p
    z=np.load(p,allow_pickle=False)
    if {'normalized_loss','parent_normalized_loss','query_ids'}.issubset(z.files):
        ids=z['query_ids'];candidate=z['normalized_loss'];reference=z['parent_normalized_loss']
    elif {'absolute_scaled_errors','reference_scaled_errors','ids'}.issubset(z.files):
        ids=z['ids'];candidate=z['absolute_scaled_errors'];reference=z['reference_scaled_errors']
    else:return dict(status='not_available_worker_loss_schema',independent_run_noise_calibrated=False)
    if len(np.unique(ids))!=len(ids):raise ValueError('Duplicate own-inner IDs')
    return paired_noise(candidate,reference)


def own_fold_learning_posterior(state,fold):
    """Small Bayesian ridge model of actual continuation gains, not a pretrained controller."""
    rows=[r for r in state['jobs'].values() if r['base_job'].get('fold')==fold and len(r.get('curves',[]))>=2]
    components=sorted({r['component'] for r in state['jobs'].values()})
    def vector(row):
        config=row['base_job']['config']
        return np.array([1.,float(config.get('origin')=='direct')]+[float(row['component']==c) for c in components])
    dim=2+len(components);precision=np.eye(dim);rhs=np.zeros(dim);observed=[]
    for row in rows:
        points=row['curves'];a=points[-2];b=points[-1]
        sa=a.get('inner_score',a.get('selection',{}).get('score'));sb=b.get('inner_score',b.get('selection',{}).get('score'))
        if sa is None or sb is None:continue
        gain=float(sb)-float(sa);v=vector(row);noise=max(.05,float((row.get('noise') or {}).get('band',.05)))
        precision+=np.outer(v,v)/(noise*noise);rhs+=v*gain/(noise*noise)
        observed.append(dict(source_result=row.get('last_result'),gain=gain,noise_scale=noise))
    covariance=np.linalg.inv(precision);mean=covariance@rhs
    predictions={jid:dict(expected_interval_gain=float(vector(row)@mean),
                         uncertainty=float(np.sqrt(vector(row)@covariance@vector(row))))
                 for jid,row in state['jobs'].items() if row['base_job'].get('fold')==fold}
    return dict(own_fold=fold,observations=observed,posterior_mean=mean.tolist(),
                predictions=predictions,official_outer_or_confirmation_reward=False,
                correlated_and_reused_development_views=True)


def ingest(state,jid,item,out,result):
    if result.get('stage','inner')!='inner':raise ValueError('Outer may not enter exploration')
    if result.get('official_score_used',False):raise ValueError('Official scalar not allowed as worker reward')
    for key in ('data_sha256','sources'):
        if key in item and result.get(key)!=item[key]:raise ValueError('Worker identity differs: '+key)
    completed=int(result['completed_steps']);target=int(item['target_steps'])
    if completed!=target:raise ValueError('Incomplete checkpoint segment not a completed target')
    checkpoint=Path(result['checkpoint_path'])
    if not checkpoint.is_file():raise ValueError('No actual continuation checkpoint')
    curvepath=Path(result.get('curves_path',out/'CURVES.json'))
    if not curvepath.is_absolute():curvepath=out/curvepath
    curves=read(curvepath)
    if isinstance(curves,dict):curves=curves.get('curves',curves.get('checkpoints',[]))
    if not curves:raise ValueError('No measured curve')
    row=state['jobs'][jid]
    old=int(row['completed_steps'])
    if completed<=old:raise ValueError('No progress or duplicate completed segment')
    row.update(completed_steps=completed,checkpoint_path=str(checkpoint),curves=curves,
               checkpoint_sha256=result.get('checkpoint_sha256',sha(checkpoint)),
               elapsed_seconds=row['elapsed_seconds']+float(result['elapsed_seconds']),
               seconds_per_step=float(result['elapsed_seconds'])/(completed-old),
               status='ready',last_result=str(out/'RESULT.json'),noise=noise_from_result(result,out))
    state['completed_segments']+=1


def run(args):
    directory=Path(args.run_dir);session=read(directory/'SESSION.json');state=read(directory/'STATE.json')
    config=session['config'];policy=Policy(**session['policy']);worker=Path(config['worker'])
    if sha(__file__)!=session['controller_sha256'] or sha(ROOT/'policy.py')!=session['policy_source_sha256']:
        raise ValueError('Frozen controller or policy changed; do not silently resume')
    if sha(worker)!=session['worker_sha256']:raise ValueError('Worker source changed')
    ident=identity(os.getpid());old=read(directory/'DRIVER.json') if (directory/'DRIVER.json').exists() else None
    if old and alive(old):raise RuntimeError('Already-running own driver')
    write(directory/'DRIVER.json',ident)
    if any(row.get('status')=='running' for row in state['jobs'].values()):
        raise RuntimeError('Interrupted own worker requires identity/output reconciliation before resume')
    deadline=datetime.fromisoformat(config['deadline_iso']).timestamp()
    active={};max_workers=min(int(config.get('max_workers',11)),psutil.cpu_count(logical=False) or 1)
    worker_memory=float(config.get('minimum_free_gb',3.));start_below=float(config.get('start_below_cpu_percent',92.));peak=0
    while True:
        now=time.time()
        for sid,(process,log,jid,item,out,wident) in list(active.items()):
            if process.poll() is None:continue
            log.close();del active[sid]
            try:
                if process.returncode!=0 or not (out/'RESULT.json').exists():
                    raise RuntimeError('Worker implementation/termination failure, exit='+str(process.returncode))
                ingest(state,jid,item,out,read(out/'RESULT.json'))
                event=dict(at=timestamp(),event='actual_result',job=jid,segment=sid,
                           result_sha256=sha(out/'RESULT.json'),policy_sha256=session['policy_source_sha256'])
            except Exception as exc:
                state['jobs'][jid]['status']='failed_requires_diagnosis'
                event=dict(at=timestamp(),event='implementation_failure_excluded_from_model_evidence',
                           job=jid,segment=sid,error=str(exc),traceback=traceback.format_exc())
            state['events'].append(event)
            write(directory/'STATE.json',state)
        ready=[];posteriors={fold:own_fold_learning_posterior(state,fold) for fold in sorted({r['base_job'].get('fold') for r in state['jobs'].values()})}
        for jid,row in state['jobs'].items():
            if row['status'] not in ('queued','ready'):continue
            remaining=deadline-now
            decision=decide(policy,row['curves'],row['rungs'],row['elapsed_seconds'],remaining,
                            bool(row.get('checkpoint_path') and Path(row['checkpoint_path']).is_file()),
                            row.get('noise'),cold=row['base_job']['config'].get('origin')=='direct',
                            branch_available=bool(config.get('emit_scientific_deepening_requests',True)))
            if row['completed_steps']==0:
                decision=dict(action='branch',reason='predeclared_new_mechanism_initial_probe',
                              target_steps=row['rungs'][0]) if remaining>60 else dict(action='stop',reason='deadline')
            row['last_decision']=decision
            if decision['action'] in ('stop','deepen','blocked'):
                row['status']=decision['action']
                state['events'].append(dict(at=timestamp(),event='scientific_action',job=jid,**decision))
                if decision['action']=='deepen':
                    write(directory/'deepening_requests'/(jid+'.json'),dict(at=timestamp(),job=jid,
                        parent_checkpoint=row.get('checkpoint_path'),actual_evidence=row.get('last_result'),
                        existing_family=row['component'],action='deepen',
                        required='A different supervised mechanism or representation, engineering gate and independent source freeze; no seed/epoch sweep',
                        unresolved=True,**{k:v for k,v in decision.items() if k!='action'}))
            else:
                posterior=posteriors[row['base_job']['fold']]['predictions'].get(jid,{})
                mu=posterior.get('expected_interval_gain',0.);uncertainty=posterior.get('uncertainty',0.)
                observed_gain=max(0.,mu)+policy.exploration_share*uncertainty
                ready.append((priority(policy,row)+observed_gain,jid,decision))
        ready.sort(key=lambda item:item[0],reverse=True)
        memory=psutil.virtual_memory();free=memory.available/2**30
        cpu=psutil.cpu_percent(interval=.2)
        # High utilization is authorized; aggregate headroom protects unrelated
        # workloads without looking at their PIDs/command lines. The old 75%
        # conservative gate is replaced by the agreed 92%/3GB start gate.
        while (ready and len(active)<max_workers and free>=worker_memory and cpu<=start_below
               and time.time()<deadline and not (directory/'STOP').exists()):
            score,jid,decision=ready.pop(0);row=state['jobs'][jid]
            target=decision['target_steps'];sid=f'{jid}__to{target}';out=directory/'results'/sid
            if out.exists():raise RuntimeError('Recorded segment requires review instead of repeated training: '+sid)
            item=dict(row['base_job']);item.update(id=sid,job_id=sid,target_steps=target,
                    parent_checkpoint=row.get('checkpoint_path'),
                    parent_checkpoint_sha256=row.get('checkpoint_sha256'),out=str(out),resource_threads=1)
            jobpath=directory/'jobs'/(sid+'.json');write(jobpath,item)
            logpath=directory/'logs'/(sid+'.log');logpath.parent.mkdir(parents=True,exist_ok=True)
            log=logpath.open('w',encoding='utf-8')
            process=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(worker),'--job',str(jobpath)],
                cwd=worker.parent,stdout=log,stderr=subprocess.STDOUT,
                creationflags=(subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name=='nt' else 0)
            own=identity(process.pid);active[sid]=(process,log,jid,item,out,own)
            row['status']='running';row['active_identity']=own;row['active_segment']=sid
            state['events'].append(dict(at=timestamp(),event='scientific_action_started',job=jid,
                segment=sid,priority=score,policy_sha256=session['policy_source_sha256'],**decision))
            peak=max(peak,len(active));free=psutil.virtual_memory().available/2**30
            cpu=psutil.cpu_percent(interval=.2)
            write(directory/'STATE.json',state)
        stopping=(directory/'STOP').exists() or time.time()>=deadline
        if stopping and active:
            # Identity-check only owned workers; no other workload is inspected or stopped.
            for sid,(process,log,jid,item,out,wident) in list(active.items()):
                if alive(wident):process.terminate()
                process.wait(timeout=20);log.close();state['jobs'][jid]['status']='deadline_interrupted_preserve_checkpoint'
                state['events'].append(dict(at=timestamp(),event='own_deadline_stop',job=jid,segment=sid))
            active.clear()
        write(directory/'LIVE.json',dict(at=timestamp(),running={sid:v[-1] for sid,v in active.items()},
            ready=len(ready),completed_segments=state['completed_segments'],cpu_percent=cpu,
            free_gb=free,peak_parallel=peak,deadline_iso=config['deadline_iso'],
            policy=session['policy'],GPU_used=False))
        write(directory/'LEARNING_POLICY_STATE.json',dict(at=timestamp(),own_fold_posteriors=posteriors,
            policy_source_sha256=session['policy_source_sha256'],unknown_outcomes_fabricated=False,
            finite_local_mechanism_not_complete_paper_replication=True))
        write(directory/'STATE.json',state)
        if stopping or (not active and not ready):break
        time.sleep(.5)
    write(directory/'COMPLETED.json',dict(at=timestamp(),completed_segments=state['completed_segments'],
        counts={status:sum(r['status']==status for r in state['jobs'].values()) for status in sorted({r['status'] for r in state['jobs'].values()})},
        peak_parallel=peak,new_official_score=None,outer_or_confirmation_reward=False))


def snapshot(args):
    directory=Path(args.run_dir)
    result={name:read(directory/name) for name in ('LIVE.json','COMPLETED.json','FAILED.json') if (directory/name).exists()}
    if (directory/'DRIVER.json').exists():
        own=read(directory/'DRIVER.json');result['driver']=dict(identity=own,alive=alive(own))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','snapshot'))
    parser.add_argument('--run-dir',required=True);parser.add_argument('--config')
    args=parser.parse_args()
    try:globals()[args.action](args)
    except Exception:
        if args.action=='run':write(Path(args.run_dir)/'FAILED.json',dict(at=timestamp(),traceback=traceback.format_exc()))
        raise
