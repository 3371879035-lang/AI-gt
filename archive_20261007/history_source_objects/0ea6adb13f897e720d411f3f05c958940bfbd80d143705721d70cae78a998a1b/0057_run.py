"""Actual CPU research cycles; replay outcomes and official scores are never labels."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHAMPION = HERE.parent / 'v20y_final_20260926'
sys.path.insert(0, str(CHAMPION))
from core import ALL_FEATURES, metrics, read_train
from v20y_model import V20Y, TARGETS

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def source_hashes():
    paths = list(HERE.glob('*.py')) + list(CHAMPION.glob('*.py'))
    return {str(p.relative_to(REPO)).replace('\\','/'): sha(p) for p in paths}

def archive_source(out, hashes):
    version=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
    destination=Path(out)/'source_versions'/version
    for name,digest in hashes.items():
        target=destination/name
        if target.exists():
            if sha(target)!=digest:raise ValueError('Archived source corruption')
        else:
            if sha(REPO/name)!=digest:raise ValueError('Cannot reconstruct missing historical source')
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((REPO/name).read_bytes())
    write(destination/'HASHES.json',hashes)
    return version

def data_hashes():
    return {p.name: sha(p) for p in (CHAMPION/'data').glob('train_*.csv')}

def checked_baseline(task):
    path=Path(task['path']);meta=read(path.with_suffix('.json'))
    if sha(path)!=meta['prediction_sha256']:raise ValueError('Baseline prediction hash mismatch')
    if sha(path.with_suffix('.joblib'))!=meta['model_sha256']:raise ValueError('Baseline model hash mismatch')
    arrays=np.load(path)
    if arrays['train'].tolist()!=task['train'] or arrays['valid'].tolist()!=task['valid']:
        raise ValueError('Baseline row membership mismatch')
    if set(task['train']) & set(task['valid']):raise ValueError('Baseline split overlaps')
    return arrays

def baseline_task(task):
    import joblib
    data = read_train(CHAMPION/'data')
    tr, va = np.array(task['train']), np.array(task['valid'])
    assert not set(tr) & set(va)
    started = now(); t = time.perf_counter()
    model = V20Y().fit(data.iloc[tr])
    prediction = model.predict(data.iloc[va].drop(columns=TARGETS))
    path = Path(task['path']); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, train=tr, valid=va, pred=prediction)
    joblib.dump(model, path.with_suffix('.joblib'), compress=3)
    result = {'fold': task['fold'], 'train_rows': len(tr), 'valid_rows':len(va),
              'started_at': started, 'completed_at': now(), 'seconds':time.perf_counter()-t,
              'metrics':metrics(data.iloc[va][TARGETS].to_numpy(), prediction),
              'prediction_sha256':sha(path), 'model_sha256':sha(path.with_suffix('.joblib')),
              'train_ids':data.iloc[tr].sample_id.astype(str).tolist(),
              'valid_ids':data.iloc[va].sample_id.astype(str).tolist()}
    write(path.with_suffix('.json'),result)
    return result

def prepare(out, workers=3):
    from sklearn.model_selection import train_test_split, KFold
    out=Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest=out/'PROTOCOL.json'
    data=read_train(CHAMPION/'data')
    if manifest.exists():
        old=read(manifest)
        if old['data_hashes'] != data_hashes(): raise ValueError('Training data changed')
        if old['champion_pointer_sha256'] != sha(REPO/'CURRENT_BEST.json'):
            raise ValueError('Official pointer changed')
        tasks=old['fold_tasks']
    else:
        dev, locked=train_test_split(np.arange(len(data)),test_size=.25,random_state=26092631)
        tasks=[]
        for i,(tr,va) in enumerate(KFold(3,shuffle=True,random_state=26092641).split(dev)):
            tasks.append({'fold':f'dev{i}', 'train':dev[tr].tolist(), 'valid':dev[va].tolist(),
                          'path':str(out/'baseline'/f'dev{i}.npz')})
        tasks.append({'fold':'confirmation','train':dev.tolist(),'valid':locked.tolist(),
                      'path':str(out/'baseline'/'confirmation.npz')})
        write(manifest,{'created_at':now(),'data_hashes':data_hashes(),
            'champion_pointer_sha256':sha(REPO/'CURRENT_BEST.json'),'fold_tasks':tasks,
            'worker_limit':workers,'thread_limit_per_worker':1,
            'protocol':'3 development folds inside 75%; 25% confirmation after recipe selection',
            'limit':'Historical research has used these rows before. This is a newly frozen comparison, not an untouched independent historical holdout.',
            'competition_test_used':False,
            'versions':{n:importlib.metadata.version(n) for n in ('numpy','pandas','scipy','scikit-learn','catboost','torch','pytest')},
            'python':sys.version,'rows':len(data)})
    pending=[t for t in tasks if not Path(t['path']).with_suffix('.json').exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(baseline_task,t) for t in pending]
        for f in as_completed(futures):
            r=f.result();print('BASELINE',r['fold'],r['metrics'],round(r['seconds'],2),flush=True)
    for task in tasks:checked_baseline(task)
    return tasks

def map_prediction(base, raw, recipe):
    alpha=float(recipe.get('mix',1.0))
    if alpha<=0 or not np.isfinite(alpha): raise ValueError('inert or invalid mix')
    mapped=np.asarray(base,float).copy()
    scope=recipe.get('target_scope','both')
    if scope not in ('both','iron','time'): raise ValueError('bad target scope')
    columns={'both':[0,1],'iron':[0],'time':[1]}[scope]
    mapped[:,columns]+=alpha*(np.asarray(raw)[:,columns]-mapped[:,columns])
    if not np.isfinite(mapped).all() or (mapped<=0).any(): raise ValueError('nonpositive extrapolation')
    return mapped

def delta(y, base, candidate):
    bm,cm=metrics(y,base),metrics(y,candidate)
    di=50*(bm['wmape_iron']-cm['wmape_iron'])
    dt=50*(bm['wmape_time']-cm['wmape_time'])
    return {'delta_iron':di,'delta_time':dt,'delta_score':di+dt}, cm

def fit_job(job, fold_tasks, out, source_expected):
    from learners import fit_predict
    from threadpoolctl import threadpool_limits
    if source_hashes()!=source_expected: raise ValueError('Source changed during frozen execution')
    out=Path(out); recipe=job.get('recipe',job)
    ident=job.get('id',job.get('job_id',job.get('fingerprint')))
    if not ident: raise ValueError('Job needs immutable ID')
    directory=out/'jobs'/ident
    result_path=directory/'result.json'
    if result_path.exists():
        r=read(result_path)
        if r['recipe']!=recipe or r['source_hashes']!=source_expected: raise ValueError('Resume identity mismatch')
        if r.get('seed')!=job.get('seed'):raise ValueError('Resume seed mismatch')
        if r['data_hashes']!=data_hashes():raise ValueError('Resume data mismatch')
        if r.get('fold_contract') != [{k:t[k] for k in ('fold','train','valid')} for t in fold_tasks]:
            raise ValueError('Resume fold contract mismatch')
        if any(sha(directory/n)!=v for n,v in r.get('prediction_hashes',{}).items()):
            raise ValueError('Resume prediction corruption')
        return r
    directory.mkdir(parents=True,exist_ok=True)
    data=read_train(CHAMPION/'data')
    started=now(); t=time.perf_counter()
    record={**job,'id':ident,'recipe':recipe,'started_at':started,'historical_partial':False,
            'evidence_group':'v2_training_rows_2754','source_hashes':source_expected,
            'data_hashes':data_hashes(),'folds':[],
            'fold_contract':[{k:t[k] for k in ('fold','train','valid')} for t in fold_tasks]}
    try:
        ys=[]; bs=[]; ps=[]; rs=[]
        for task in fold_tasks:
            f=checked_baseline(task);tr,va=f['train'],f['valid'];base=f['pred']
            if set(tr)&set(va):raise ValueError('fold overlap')
            with threadpool_limits(limits=1):
                pred,meta=fit_predict(recipe,data.iloc[tr][ALL_FEATURES].to_numpy(float),
                    data.iloc[tr][TARGETS].to_numpy(float),data.iloc[va][ALL_FEATURES].to_numpy(float),
                    seed=int(job.get('seed',260926))+int(task.get('seed_offset',0)),feature_names=ALL_FEATURES)
            pred=np.asarray(pred,float)
            y=data.iloc[va][TARGETS].to_numpy(float)
            mapped=map_prediction(base,pred,recipe)
            # Save predictions BEFORE validation labels are used for metrics.
            np.savez_compressed(directory/(task['fold']+'.npz'),valid=va,pred=mapped,raw=pred)
            gains,score=delta(y,base,mapped); raw_gains,raw_score=delta(y,base,pred)
            record['folds'].append({'fold':task['fold'],'outcome':gains,'metrics':score,
                'raw_outcome':raw_gains,'raw_metrics':raw_score,'learner':meta,
                'train_ids_sha256':hashlib.sha256(data.iloc[tr].sample_id.to_json().encode()).hexdigest(),
                'valid_ids_sha256':hashlib.sha256(data.iloc[va].sample_id.to_json().encode()).hexdigest()})
            ys.append(y);bs.append(base);ps.append(mapped);rs.append(pred)
        record['outcome'],record['metrics']=delta(np.concatenate(ys),np.concatenate(bs),np.concatenate(ps))
        record['raw_outcome'],record['raw_metrics']=delta(np.concatenate(ys),np.concatenate(bs),np.concatenate(rs))
        record['status']='completed';record['prediction_hashes']={p.name:sha(p) for p in directory.glob('*.npz')}
    except Exception:
        record['status']='failed';record['error']=traceback.format_exc()
    record.update(completed_at=now(),cost=time.perf_counter()-t)
    try:
        import psutil
        mem=psutil.Process().memory_info()
        record['process_peak_rss_bytes']=getattr(mem,'peak_wset',mem.rss)
        record['memory_measurement']='process lifetime peak working set on Windows; includes interpreter and previous jobs'
    except ImportError:
        pass
    write(result_path,record)
    return record

def execute(jobs,tasks,out,workers,source):
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(fit_job,j,tasks,out,source):j for j in jobs}
        for f in as_completed(futures):
            r=f.result();results.append(r)
            print('JOB',r['id'],r.get('island'),r['status'],r.get('outcome'),round(r['cost'],2),flush=True)
    return sorted(results,key=lambda x:x['id'])

def normalize_job(j,r,i):
    from engine import fingerprint
    job=dict(j);recipe=dict(j.get('recipe',j))
    # Selected jobs normally have recipe nested; metadata never enters the learner.
    job['recipe']=recipe
    fp=fingerprint(recipe)
    job['id']=f'r{r:02d}_{i}_{fp[:12]}'
    job['seed']=260926
    job.setdefault('lineage_id',job.get('parent_id') or job['id'])
    job.setdefault('depth',recipe.get('depth',0))
    job['round_index']=r
    return job

def cycle(out,rounds=3,workers=3,allow_source_evolution=False):
    from history import import_history
    from engine import generate_population,replay,select_jobs,fingerprint
    out=Path(out); tasks=prepare(out,workers); dev=[t for t in tasks if t['fold'].startswith('dev')]
    source=source_hashes()
    frozen=out/'SOURCE_HASHES.json'
    if frozen.exists() and read(frozen)!=source:
        archive_source(out,read(frozen))
        if not allow_source_evolution:raise ValueError('Source changed: archive old version and explicitly allow source evolution')
    version=archive_source(out,source)
    write(frozen,source)
    historical=import_history(REPO)
    write(out/'IMPORTED_HISTORY.json',historical)
    histories=list(historical)
    for r in range(rounds):
        rd=out/f'round_{r:02d}';rd.mkdir(exist_ok=True)
        if (rd/'RESULTS.json').exists():
            histories+=read(rd/'RESULTS.json');continue
        start=time.perf_counter()
        if (rd/'JOBS.json').exists():
            if read(rd/'DREAM_STATS.json')['source_hashes']!=source:
                raise ValueError('Cannot change source within an unfinished round')
            jobs=read(rd/'JOBS.json')
        else:
            proposal_path=HERE/'agent_proposals'/f'round_{r:02d}.json'
            if not proposal_path.exists():
                raise FileNotFoundError(f'Agent must read actual prior results and author next programs: {proposal_path}')
            payload=read(proposal_path)
            proposals=payload if isinstance(payload,list) else payload.get('programs',payload.get('proposals'))
            if not proposals:raise ValueError('Agent proposal batch is empty')
            write(rd/'AGENT_PROPOSALS.json',payload)
            population=generate_population(histories,n=4096,seed=260926+r*1009,round_index=r,proposals=proposals)
            write(rd/'POPULATION.json',population)
            real_costs=[x['cost'] for x in histories if not x.get('historical_partial',True) and x.get('status')=='completed']
            replay_budget=max(max(real_costs,default=0),sum(real_costs)*.5,12)
            replayed=[replay(p,histories,budget=replay_budget) for p in population]
            write(rd/'REPLAY.json',replayed)
            selected=select_jobs(population,histories,round_index=r,count=6,replay_results=replayed)
            jobs=[normalize_job(j,r,i) for i,j in enumerate(selected)]
            write(rd/'JOBS.json',jobs)
            write(rd/'DREAM_STATS.json',{'policies':len(population),'seconds':time.perf_counter()-start,
                'history_nodes':len(histories),'source_hashes':source,'selected_jobs':len(jobs),
                'source_version':version,
                'agent_proposal_sha256':sha(proposal_path),'replay_budget_seconds':replay_budget,
                'note':'Generated typed programs; not 4096 LLM calls or predictions for unseen models.'})
        print('ROUND',r,'selected',[(j.get('island'),j['recipe']) for j in jobs],flush=True)
        results=execute(jobs,dev,out,workers,source)
        write(rd/'RESULTS.json',results);histories+=results
        write(out/'REAL_HISTORY.json',[x for x in histories if not x.get('historical_partial',True)])
        if sha(REPO/'CURRENT_BEST.json')!=read(out/'PROTOCOL.json')['champion_pointer_sha256']:
            raise ValueError('Research changed official champion')
    return [x for x in histories if not x.get('historical_partial',True)]

def confirm(out,workers=3):
    out=Path(out);hist=read(out/'REAL_HISTORY.json')
    completed=[r for r in hist if r['status']=='completed']
    if not completed:raise ValueError('No completed research nodes')
    source=source_hashes()
    if source!=read(out/'SOURCE_HASHES.json'):raise ValueError('Source changed')
    selection_path=out/'FROZEN_CONFIRMATION_SELECTION.json'
    if selection_path.exists(): selected=read(selection_path)
    else:
        # Predeclared: three component winners, selected on development data only.
        winners={max(completed,key=lambda r:r['outcome'][k])['id'] for k in ('delta_score','delta_iron','delta_time')}
        selected=[r for r in completed if r['id'] in winners]
        selected=[{k:r[k] for k in ('id','recipe','island','seed','parent_id','lineage_id','depth') if k in r} for r in selected]
        write(selection_path,selected)
    tasks=[t for t in read(out/'PROTOCOL.json')['fold_tasks'] if t['fold']=='confirmation']
    results=execute(selected,tasks,out/'confirmation',workers,source)
    write(out/'CONFIRMATION.json',results)
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','cycle','confirm'])
    p.add_argument('--out',type=Path,default=HERE/'runs'/'cpu_v2_01')
    p.add_argument('--workers',type=int,default=3);p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--allow-source-evolution',action='store_true')
    a=p.parse_args()
    if not 1<=a.workers<=4:raise ValueError('Worker budget is 1..4')
    if a.command=='prepare':prepare(a.out,a.workers)
    elif a.command=='cycle':cycle(a.out,a.rounds,a.workers,a.allow_source_evolution)
    else:confirm(a.out,a.workers)

if __name__=='__main__':main()
