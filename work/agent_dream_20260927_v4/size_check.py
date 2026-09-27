"""Predeclared nested-size check: fresh Iron OOF pipeline, frozen matched Time controls."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import importlib.util
import sys
import time
import traceback
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
RUN=HERE/'runs/r19b_size'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod


old=load('_size_contract',WORK/'structural_dream_20260927_r14_scale/research.py')
read,write,sha,verify=old.read,old.write,old.sha,old.verify


def reference(arrays,fold,size):
    tr,va=old.rows_for_size(fold,size)
    if arrays['train'].tolist()!=tr or arrays['valid'].tolist()!=va:
        raise ValueError('Reference row identity/order differs')
    raw=np.mean([arrays[f'product_{s}'] for s in (260927,260928)],0)
    return old.deploy(arrays['mdv2'],raw)


def iron_only(base,raw):
    out=base.copy();out[:,0]=raw[:,0];return out


def freeze():
    if RUN.exists():raise FileExistsError('Size run already exists')
    results=read(HERE/'R19B_RESULTS.json')
    if results['delta']<=0:raise ValueError('No positive development trigger')
    ex=read(HERE/'runs/r19b/EXECUTION.json')
    if ex['status']!='completed':raise ValueError('Development unfinished')
    hashes=dict(ex['input_sha256'])
    batch=read(WORK/'structural_dream_20260927_r19b_oof_mix/runs/dev0/BATCH.json')
    hashes.update(batch['jobs'][0]['source_hashes'])
    prior=WORK/'structural_dream_20260927_r14_scale/runs/sensitivity0'
    f=read(prior/'PROTOCOL.json')['fold'];caches={}
    extra=[Path(__file__),HERE/'test_size_check.py',HERE/'R19B_RESULTS.json',
           Path(old.__file__),old.CONTRACT,prior/'PROTOCOL.json',
           WORK/'structural_dream_20260927/resource_scheduler.py']
    for size in ('small','full'):
        folder=prior/'jobs'/f'r14_scale_{size}'
        record=read(folder/'result.json');path=folder/'prediction.npz'
        if record['status']!='completed' or sha(path)!=record['prediction_sha256']:
            raise ValueError('Historical size prediction not verified')
        with np.load(path) as arrays:reference(arrays,f,size)
        caches[size]=path.relative_to(REPO).as_posix();extra.extend([path,folder/'result.json'])
    for path in extra:hashes[path.relative_to(REPO).as_posix()]=sha(path)
    verify(hashes)
    p=dict(created_at=old.now(),fold=f,source_and_input_sha256=hashes,caches=caches,
           seed=260927,recipe=dict(mode='oof_mix'),
           data_role='Reused sensitivity rows; not a new independent holdout',
           refit='Fresh complete Iron OOF calibration and full-training Iron models at each size. Matched Time control reused unchanged.',
           all_components_refit=False,official_score_used=False,
           decision='Compare paired Iron contribution at each size; no validation weight sweep. A loss at full size stops submission preparation for this branch.')
    write(RUN/'PROTOCOL.json',p);jobs=[]
    for size in ('small','full'):
        job=dict(id='r19b_size_'+size,size=size,protocol_sha256=sha(RUN/'PROTOCOL.json'))
        path=RUN/'queue'/f'{size}.json';write(path,job)
        jobs.append(dict(id=job['id'],command=[r'D:\python\python.exe',str(Path(__file__)),'worker',str(path)],
                         cwd=str(REPO),threads=1,estimate_gib=1.5,resource_group='oof_size_pipeline'))
    write(RUN/'BATCH.json',dict(scheduler_jobs=jobs,protocol_sha256=sha(RUN/'PROTOCOL.json')))


def worker(path):
    job=read(path);out=RUN/'jobs'/job['id'];start=time.perf_counter()
    if out.exists():raise FileExistsError('Never overwrite a result')
    out.mkdir(parents=True);record=dict(proposal=job,started_at=old.now())
    try:
        p=read(RUN/'PROTOCOL.json')
        if sha(RUN/'PROTOCOL.json')!=job['protocol_sha256']:raise ValueError('Protocol changed')
        verify(p['source_and_input_sha256'])
        module=load('_r19b_size_model',WORK/'structural_dream_20260927_r19b_oof_mix/neural.py')
        sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
        data=core.read_train(old.DATA);tr,va=old.rows_for_size(p['fold'],job['size'])
        x=data[core.ALL_FEATURES].to_numpy(float);y=data[old.TARGETS].to_numpy(float)
        raw,meta=module.fit_predict(p['recipe'],x[tr],y[tr],x[va],seed=p['seed'],feature_names=core.ALL_FEATURES)
        with np.load(REPO/p['caches'][job['size']]) as cached:base=reference(cached,p['fold'],job['size'])
        discrepancy=float(abs(meta['baseline_predictions'][:,0]-base[:,0]).max())
        if discrepancy>1e-8:raise ValueError('Refitted Iron baseline differs from same-size history')
        alpha=module.weight(y[tr,0],meta['oof_baseline'][:,0],meta['oof_candidate'][:,0])
        if alpha!=meta['alpha']:raise ValueError('Training coefficient differs')
        seen=[]
        for part in meta['oof_parts']:
            if set(part['train'])&set(part['valid']) or set(part['train'])|set(part['valid'])!=set(range(len(tr))):
                raise ValueError('Invalid OOF split')
            seen.extend(part['valid'])
        if sorted(seen)!=list(range(len(tr))):raise ValueError('Incomplete OOF coverage')
        pred=iron_only(base,raw)
        arrays={k:v for k,v in meta.items() if isinstance(v,np.ndarray)}
        np.savez_compressed(out/'prediction.npz',train=np.array(tr),valid=np.array(va),raw=raw,baseline=base,prediction=pred,**arrays)
        b=old.metric(y[va],base);c=old.metric(y[va],pred)
        record.update(status='completed',learner=old.clean(meta),baseline=b,candidate=c,delta=c['score']-b['score'],
                      train_rows=len(tr),valid_rows=len(va),baseline_replay_max_difference=discrepancy,
                      prediction_sha256=sha(out/'prediction.npz'))
        verify(p['source_and_input_sha256'])
    except Exception:record.update(status='failed',error=traceback.format_exc())
    record.update(seconds=time.perf_counter()-start,completed_at=old.now());write(out/'result.json',record)
    print(record['status'],flush=True)
    return 0 if record['status']=='completed' else 1


def run():
    scheduler=load('_size_scheduler',WORK/'structural_dream_20260927/resource_scheduler.py')
    batch=read(RUN/'BATCH.json');verify(read(RUN/'PROTOCOL.json')['source_and_input_sha256'])
    result=scheduler.execute_jobs(batch['scheduler_jobs'],RUN/'scheduler',reserve_gib=2.5,
                                  reserve_threads=2,target_cpu_percent=85,ramp_interval=4.,warmup_seconds=8.)
    verify(read(RUN/'PROTOCOL.json')['source_and_input_sha256']);write(RUN/'EXECUTION.json',result)
    print(result['status'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','run','worker']);parser.add_argument('path',nargs='?')
    args=parser.parse_args()
    if args.action=='worker':sys.exit(worker(args.path))
    elif args.action=='freeze':freeze()
    else:run()
