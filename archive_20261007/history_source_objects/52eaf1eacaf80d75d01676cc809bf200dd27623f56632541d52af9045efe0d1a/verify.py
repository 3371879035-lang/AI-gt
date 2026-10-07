"""Freeze own-inner structural decisions before target-blind matched refits."""
import argparse,os,shutil,traceback
from datetime import datetime
from pathlib import Path
import numpy as np
from common import ROOT,read,write,sha
from resource_runner import batch,identity,alive
from verification_worker import load_blind
from sensitivity_context_model import DOMAINS,critic

HISTORY=Path(r'D:\AI+钢铁\research\afternoon_dream_20261001')
SEARCH=ROOT.parent/'sensitivity_context_v14'

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Immutable verification exists')
    s=read(SEARCH/'SESSION.json');r=read(SEARCH/'REPORT.json')
    if r['status']!='SENSITIVITY_CONTEXT_COMPLETED_NEEDS_SUPERVISOR':raise ValueError('Inner search not complete')
    old=read(HISTORY/'hierarchical_verification_v11/SESSION.json')
    oldjobs=read(HISTORY/'hierarchical_verification_v11/FROZEN_JOBS.json');choices={};folds=[]
    cache=read(ROOT.parent/'sensitivity_outer_cache_v14/READY.json')
    if cache['status']!='OUTER_SENSITIVITY_BLIND_READY':raise ValueError('Outer gradient cache incomplete')
    for originalf in old['folds']:
        f=dict(originalf);cf=next(x for x in cache['folds'] if x['fold']==f['fold']);f['data']=cf['data'];f['data_sha256']=cf['data_sha256']
        fold=f['fold'];load_blind(f['data'])
        if sha(f['data'])!=f['data_sha256']:raise ValueError('Lawful teacher cache changed')
        tree=read(SEARCH/'controllers'/f'{fold}_TREE.json');good=[n for n in tree if n['status']=='completed']
        cs=[('fold_winner',r['folds'][fold]['best_inner'])]
        for family in DOMAINS['family']:
            for target in DOMAINS['target']:
                members=[n for n in good if n['graph']['family']==family and n['graph']['target']==target]
                if members:cs.append((family+'_'+target,max(members,key=lambda n:n['actual_selected_delta'])))
        choices[fold]=[]
        for role,n in cs:
            critic(n['graph']);result=SEARCH/'results'/n['job_id']/'RESULT.json';actual=read(result)
            if not actual['exact_model_replay'] or actual['selected_steps']!=n['selected_steps'] or actual['mix']!=n['mix']:raise ValueError('Inner choice changed')
            choices[fold].append(dict(role=role,graph=n['graph'],steps=n['selected_steps'],mix=n['mix'],source_job=n['job_id'],source_result_sha256=sha(result)))
        refs={}
        for role in ('paired_mean_control','multi_fit_control'):
            original=next(j for j in oldjobs if j['fold']==fold and j['role']==role)
            choices[fold].append({k:original[k] for k in ('role','graph','steps','mix','source_job','source_result_sha256')})
            out=HISTORY/'hierarchical_verification_v11/results'/f'{fold}_{role}';rr=read(out/'RESULT.json')
            if rr['query_targets_present'] or not rr['exact_model_replay'] or sha(out/'prediction.npz')!=rr['prediction_sha256']:raise ValueError('Historical control invalid')
            refs[role]=dict(prediction=str(out/'prediction.npz'),sha256=rr['prediction_sha256'])
        folds.append(dict(fold=fold,data=f['data'],data_sha256=f['data_sha256'],references=refs,original_final=f['original_final'],original_final_sha256=f['original_final_sha256']))
    write(ROOT/'FROZEN_CHOICES.json',dict(choices=choices,frozen_at=datetime.now().astimezone().isoformat(),source_inner_report_sha256=sha(SEARCH/'REPORT.json'),all_graph_epoch_mix_choices_only_same_fold_inner=True,outer_targets_not_read=True))
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for n in sources:shutil.copy2(ROOT/n,snap/n)
    jobs=[]
    for f in folds:
        for c in choices[f['fold']]:
            jid=f"{f['fold']}_{c['role']}";jobs.append(dict(c,id=jid,fold=f['fold'],script='verification_worker.py',out=str(ROOT/'results'/jid),data=f['data'],data_sha256=f['data_sha256'],sources=sources,seed=s['seed']))
    write(ROOT/'FROZEN_JOBS.json',jobs)
    write(ROOT/'SESSION.json',dict(folds=folds,sources=sources,seed=s['seed'],frozen_choices_sha256=sha(ROOT/'FROZEN_CHOICES.json'),frozen_jobs_sha256=sha(ROOT/'FROZEN_JOBS.json'),source_search_sha256=sha(SEARCH/'SESSION.json'),local_only=True,reused_development_outer=True,original_confirmation_not_opened=True,official_score_used=False))
    print('Frozen '+str(len(jobs))+' local-context refits; all choices are inner-only',flush=True)

def prediction(out,ids):
    r=read(out/'RESULT.json')
    if r['query_targets_present'] or not r['exact_model_replay'] or sha(out/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Invalid frozen output')
    with np.load(out/'prediction.npz',allow_pickle=False) as z:
        if not np.array_equal(z['query_ids'],ids):raise ValueError('Row alignment changed')
        return z['prediction'].copy()

def metrics(s,jobs):
    rows=[]
    for f in s['folds']:
        fold=f['fold'];d=load_blind(f['data']);ids=d['query_ids'];controls={}
        for role,ref in f['references'].items():
            if sha(ref['prediction'])!=ref['sha256']:raise ValueError('Historical control source changed')
            with np.load(ref['prediction'],allow_pickle=False) as z:
                if not np.array_equal(z['query_ids'],ids):raise ValueError('History IDs changed')
                history=z['prediction'].copy()
            actual=prediction(ROOT/'results'/f'{fold}_{role}',ids)
            if not np.array_equal(actual,history):raise ValueError('Control no longer exact: '+role)
            controls[role]=actual
        # This is the first external outer-label read, after all fits and controls.
        if sha(f['original_final'])!=f['original_final_sha256']:raise ValueError('Metric source changed')
        with np.load(f['original_final'],allow_pickle=False) as z:
            truth=z['y'][z['valid_idx'],1];parent=z['parent'][:,1].copy()
        if not np.array_equal(parent,d['query_parent']):raise ValueError('Different matched T2')
        den=np.abs(truth).sum();errors={name:np.abs(truth-p) for name,p in dict(T2=parent,**controls).items()}
        for j in (j for j in jobs if j['fold']==fold):
            p=prediction(Path(j['out']),ids);err=np.abs(truth-p)
            row=dict(fold=fold,role=j['role'],graph=j['graph'],steps=j['steps'],mix=j['mix'],wmape_time=float(err.sum()/den),control_replays_byte_exact=True)
            row.update({f'delta_total_vs_matched_{name}':float(50*(e-err).sum()/den) for name,e in errors.items()});rows.append(row)
    means={role:{k:float(np.mean([r[k] for r in rows if r['role']==role])) for k in rows[0] if k.startswith('delta_total_')} for role in {r['role'] for r in rows}}
    write(ROOT/'REPORT.json',dict(status='SENSITIVITY_CONTEXT_MATCHED_OUTER_COMPLETED',results=rows,mean_deltas=means,local_only=True,reused_development_outer=True,original_confirmation_not_opened=True,official_reward_used=False,submission_created=False,no_absolute_combined_score=True))

def run():
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',dict(identity=identity(os.getpid()),started_at=datetime.now().astimezone().isoformat()))
    try:
        s=read(ROOT/'SESSION.json')
        for n,h in s['sources'].items():
            if sha(ROOT/n)!=h or sha(ROOT/'snapshots/frozen'/n)!=h:raise ValueError('Frozen source changed')
        if sha(ROOT/'FROZEN_CHOICES.json')!=s['frozen_choices_sha256'] or sha(ROOT/'FROZEN_JOBS.json')!=s['frozen_jobs_sha256']:raise ValueError('Frozen choices changed')
        jobs=read(ROOT/'FROZEN_JOBS.json');write(ROOT/'PHASE.json',dict(phase='target_blind_matched_refits',jobs=len(jobs)))
        runtime=batch(jobs)
        if any(not (Path(j['out'])/'RESULT.json').exists() for j in jobs):raise RuntimeError('Incomplete blind batch')
        metrics(s,jobs);write(ROOT/'BATCH_RUNTIME.json',runtime);write(ROOT/'PHASE.json',dict(phase='completed_requires_supervisor'))
    except Exception:write(ROOT/'FAILED.json',dict(traceback=traceback.format_exc()));raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)

def snapshot():
    d=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    print(__import__('json').dumps(dict(time=datetime.now().astimezone().isoformat(),driver=d,driver_alive=bool(d and alive(d['identity'])),phase=read(ROOT/'PHASE.json') if (ROOT/'PHASE.json').exists() else None,live=read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,completed=len(list((ROOT/'results').glob('*/RESULT.json'))),failures=[str(p) for p in (ROOT/'results').glob('*/FAILED.json')],driver_failure=read(ROOT/'FAILED.json') if (ROOT/'FAILED.json').exists() else None,report=read(ROOT/'REPORT.json') if (ROOT/'REPORT.json').exists() else None),ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','snapshot']);a=p.parse_args();{'prepare':prepare,'run':run,'snapshot':snapshot}[a.mode]()
