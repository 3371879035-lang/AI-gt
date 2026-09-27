"""Resumable teacher/correction diagnostics on immutable V20Y folds.
No hidden test data is read. Model selection is separate from score computation.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json,hashlib,time,argparse,sys,traceback
from datetime import datetime,timezone
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from run import HERE,CHAMPION,REPO,read,write,sha,read_train,ALL_FEATURES,TARGETS,checked_baseline,delta,map_prediction
from teacher_calibration import HistoricalComponentTeacher,build_teacher_oof,TeacherCorrection
from learners import Representation,TargetTransform,_neural,_history_components
OUT=REPO/'continuation_runs'


def source_hashes():
    return {p.name:sha(p) for p in [HERE/'calibration_experiment.py',HERE/'teacher_calibration.py',HERE/'learners.py',CHAMPION/'v16_pipeline.py',CHAMPION/'core.py']}


def recovered_tasks():
    source=HERE/'runs/cpu_v2_01'
    tasks=read(source/'PROTOCOL.json')['fold_tasks']
    for t in tasks:
        t['path']=str(source/'baseline'/f'{t["fold"]}.npz')
        checked_baseline(t)
    return tasks


def teacher_cache(fold,seed=260927):
    d=read_train(CHAMPION/'data');task=next(t for t in recovered_tasks() if t['fold']==fold)
    tr,va=np.asarray(task['train']),np.asarray(task['valid'])
    x,y=d[ALL_FEATURES].to_numpy(float),d[TARGETS].to_numpy(float)
    directory=OUT/'teacher_cache'/f'{fold}_s{seed}';record=directory/'CACHE.json'
    contract={'fold':fold,'seed':seed,'train':tr.tolist(),'valid':va.tolist(),
              'data_hashes':{n:sha(CHAMPION/'data'/n) for n in ('train_samples.csv','train_features.csv')},
              'source_hashes':source_hashes()}
    if record.exists():
        meta=read(record)
        if meta['contract']!=contract:raise ValueError('Teacher cache provenance changed')
        if sha(directory/'predictions.npz')!=meta['prediction_sha256'] or sha(directory/'teacher.joblib')!=meta['teacher_sha256']:
            raise ValueError('Corrupt teacher cache')
        return directory
    start=time.perf_counter();started=datetime.now(timezone.utc).isoformat();holder=[]
    def predictor(tx,ty,qx):
        model=HistoricalComponentTeacher(ALL_FEATURES).fit(tx,ty)
        holder[:]=[model]
        return model.predict(qx)
    with threadpool_limits(limits=1):
        oof,query,trace=build_teacher_oof(x[tr],y[tr],x[va],tr,seed=seed,predictor=predictor)
    directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory/'predictions.npz',oof=oof,query=query,train=tr,valid=va)
    joblib.dump(holder[0],directory/'teacher.joblib',compress=3)
    # Label use for diagnostics occurs only AFTER teacher outputs have been saved.
    b=checked_baseline(task)['pred'];g,m=delta(y[va],b,query)
    write(record,{'contract':contract,'trace':trace,'teacher_fits':4,'component_fits':8,
                  'seconds':time.perf_counter()-start,'started_at':started,'completed_at':datetime.now(timezone.utc).isoformat(),
                  'prediction_sha256':sha(directory/'predictions.npz'),'teacher_sha256':sha(directory/'teacher.joblib'),
                  'teacher_vs_v20y':g,'teacher_metrics':m,'source':'historical_components_not_full_V16',
                  'correction_training_labels':'outer_train_only','outer_labels_used_for_teacher_fit':False})
    print('CACHE',fold,g,round(time.perf_counter()-start,2),flush=True)
    return directory


def evaluate(spec,fold):
    ident=spec['id'];directory=OUT/'jobs'/ident/fold;path=directory/'RESULT.json'
    contract={'recipe':spec,'fold':fold,'source_hashes':source_hashes()}
    if path.exists():
        r=read(path)
        if r['contract']!=contract:raise ValueError('Result resume contract mismatch')
        if r.get('status')=='completed' and sha(directory/'predictions.npz')!=r['prediction_sha256']:raise ValueError('Result corrupted')
        return r
    started=datetime.now(timezone.utc).isoformat();t0=time.perf_counter()
    d=read_train(CHAMPION/'data');task=next(t for t in recovered_tasks() if t['fold']==fold)
    tr,va=np.array(task['train']),np.array(task['valid']);x=d[ALL_FEATURES].to_numpy(float);y=d[TARGETS].to_numpy(float)
    cache=teacher_cache(fold,int(spec.get('teacher_seed',260927)))
    a=np.load(cache/'predictions.npz');to,te=a['oof'],a['query']
    directory.mkdir(parents=True,exist_ok=True)
    try:
        with threadpool_limits(limits=1):
            if spec.get('family')=='neural_residual':
                rep=Representation(spec.get('representation','standard'),ALL_FEATURES).fit(x[tr]);tf=TargetTransform(spec.get('coordinate','log')).fit(y[tr])
                raw,meta=_neural(rep.transform(x[tr]),y[tr],rep.transform(x[va]),tf,'residual_mlp',
                    spec.get('depth',0),spec.get('width',64),spec.get('epochs',120),spec.get('ridge',10.),
                    spec.get('lr',.001),256,spec.get('seed',260927),to,te)
                meta['model_weights_saved']=False
            else:
                model=TeacherCorrection(spec.get('mode','identity'),coordinate=spec.get('coordinate','raw'),
                    penalty=spec.get('penalty',0),target_scope=spec.get('correction_scope','both')).fit(x[tr],to,y[tr])
                raw=model.predict(x[va],te);meta=model.metadata()
                joblib.dump(model,directory/'correction.joblib',compress=3)
                meta['model_weights_saved']=True
            base=checked_baseline(task)['pred']
            recipe={'mix':spec.get('mix',1.),'target_scope':spec.get('target_scope','both')}
            p=map_prediction(base,raw,recipe)
        if not np.isfinite(raw).all() or (raw<=0).any():raise ValueError('Invalid raw output')
        np.savez_compressed(directory/'predictions.npz',valid=va,pred=p,raw=raw,teacher=te)
        gain,score=delta(y[va],base,p);raw_gain,raw_score=delta(y[va],base,raw)
        r={'contract':contract,'id':ident,'fold':fold,'status':'completed','outcome':gain,'raw_outcome':raw_gain,
           'metrics':score,'raw_metrics':raw_score,'metadata':meta,'cache':str(cache.relative_to(REPO)),
           'prediction_sha256':sha(directory/'predictions.npz'),'valid':va.tolist(),'train':tr.tolist()}
    except Exception:
        r={'contract':contract,'id':ident,'fold':fold,'status':'failed','error':traceback.format_exc()}
    r.update(started_at=started,completed_at=datetime.now(timezone.utc).isoformat(),cost=time.perf_counter()-t0)
    write(path,r);print('RESULT',ident,fold,r['status'],r.get('outcome'),round(r['cost'],2),flush=True)
    return r


def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['cache','fit']);ap.add_argument('--fold',required=True);ap.add_argument('--spec');ap.add_argument('--seed',type=int,default=260927)
    args=ap.parse_args()
    if args.command=='cache':teacher_cache(args.fold,args.seed)
    else:
        r=evaluate(read(args.spec),args.fold)
        if r['status']!='completed':raise SystemExit(2)
if __name__=='__main__':main()
