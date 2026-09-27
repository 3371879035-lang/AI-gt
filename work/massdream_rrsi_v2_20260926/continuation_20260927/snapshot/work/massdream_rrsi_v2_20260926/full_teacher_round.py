"""Complete V20Y teacher control using strictly inner-fold teacher predictions.

Outer V20Y models/predictions are immutable verified artifacts; only their inner
training counterparts are fitted afresh. Raw labels of the outer holdout never
enter these fits. This is not adding independent training examples.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,time,sys,argparse,hashlib,traceback
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from calibration_experiment import HERE,REPO,CHAMPION,read_train,read,write,sha,recovered_tasks,checked_baseline,ALL_FEATURES,TARGETS,delta,map_prediction
from v20y_model import V20Y
from teacher_calibration import TeacherCorrection
OUT=REPO/'continuation_runs'


class FullTeacher:
    def fit(self,x,y):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if x.ndim!=2 or x.shape[1]!=len(ALL_FEATURES) or y.shape!=(len(x),2):raise ValueError('Wrong historical feature width/target shape')
        d=pd.DataFrame(x,columns=ALL_FEATURES);d.insert(0,'sample_id',[f'fit_{i}' for i in range(len(x))])
        for j,c in enumerate(TARGETS):d[c]=y[:,j]
        with threadpool_limits(limits=1):self.model=V20Y().fit(d)
        return self
    def predict(self,x):
        d=pd.DataFrame(np.asarray(x,float),columns=ALL_FEATURES)
        with threadpool_limits(limits=1):return self.model.predict(d)


def code_hashes():
    return {str(p.relative_to(REPO)):sha(p) for p in [HERE/'full_teacher_round.py',HERE/'teacher_calibration.py',*(CHAMPION/p for p in ('v20y_model.py','v16_pipeline.py','v17_pipeline.py','core.py','additive.py'))]}


def prepare(fold,seed=260927):
    d=read_train(CHAMPION/'data');task=next(t for t in recovered_tasks() if t['fold']==fold)
    tr,va=np.array(task['train']),np.array(task['valid']);base=checked_baseline(task)
    directory=OUT/'full_teacher_cache'/fold;path=directory/'CACHE.json'
    contract={'train':tr.tolist(),'valid':va.tolist(),'seed':seed,'fold':fold,'source_hashes':code_hashes(),
              'data_hashes':{n:sha(CHAMPION/'data'/n) for n in ('train_samples.csv','train_features.csv')},
              'outer_prediction_sha256':sha(task['path'])}
    if path.exists():
        meta=read(path)
        if meta['contract']!=contract or sha(directory/'predictions.npz')!=meta['prediction_sha256']:raise ValueError('full teacher cache identity/corruption')
        return directory
    x,y=d[ALL_FEATURES].to_numpy(float),d[TARGETS].to_numpy(float)
    oof=np.empty((len(tr),2));trace=[];t0=time.perf_counter()
    for ti,vi in KFold(3,shuffle=True,random_state=seed).split(tr):
        model=FullTeacher().fit(x[tr[ti]],y[tr[ti]])
        oof[vi]=model.predict(x[tr[vi]])
        trace.append({'train_ids':tr[ti].tolist(),'valid_ids':tr[vi].tolist(),'fit_rows':len(ti)})
    if sorted(i for t in trace for i in t['valid_ids'])!=sorted(tr.tolist()):raise RuntimeError('OOF coverage')
    if any(set(t['train_ids'])&set(t['valid_ids']) or (set(t['train_ids'])|set(t['valid_ids']))&set(va) for t in trace):raise RuntimeError('OOF leakage')
    directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory/'predictions.npz',oof=oof,query=base['pred'],train=tr,valid=va)
    write(path,{'contract':contract,'trace':trace,'new_full_pipeline_fits':3,'reused_outer_pipeline':1,
                'seconds':time.perf_counter()-t0,'prediction_sha256':sha(directory/'predictions.npz'),
                'query_source':'verified archived V20Y same-outer-fit prediction, not all-data model',
                'outer_validation_labels_used_for_fit':False})
    print('FULL_CACHE',fold,round(time.perf_counter()-t0,2),flush=True)
    return directory


def evaluate(spec,fold):
    ident=spec['id'];directory=OUT/'jobs'/ident/fold;path=directory/'RESULT.json'
    contract={'recipe':spec,'fold':fold,'source_hashes':code_hashes()}
    if path.exists():
        r=read(path)
        if r['contract']!=contract:raise ValueError('full correction result contract')
        if r.get('status')=='completed' and sha(directory/'predictions.npz')!=r['prediction_sha256']:raise ValueError('corrupt result')
        return r
    from datetime import datetime,timezone
    started=datetime.now(timezone.utc).isoformat();t0=time.perf_counter()
    d=read_train(CHAMPION/'data');task=next(t for t in recovered_tasks() if t['fold']==fold)
    tr,va=np.array(task['train']),np.array(task['valid']);x=d[ALL_FEATURES].to_numpy(float);y=d[TARGETS].to_numpy(float)
    cache=prepare(fold,spec.get('teacher_seed',260927));a=np.load(cache/'predictions.npz')
    directory.mkdir(parents=True,exist_ok=True)
    try:
        m=TeacherCorrection(spec.get('mode','identity'),coordinate=spec.get('coordinate','raw'),penalty=spec.get('penalty',0),target_scope=spec.get('correction_scope','both')).fit(x[tr],a['oof'],y[tr])
        raw=m.predict(x[va],a['query']);base=checked_baseline(task)['pred']
        p=map_prediction(base,raw,{'mix':spec.get('mix',1.),'target_scope':spec.get('target_scope','both')})
        np.savez_compressed(directory/'predictions.npz',valid=va,pred=p,raw=raw,teacher=base)
        joblib.dump(m,directory/'correction.joblib',compress=3)
        g,score=delta(y[va],base,p);rg,rs=delta(y[va],base,raw)
        r={'id':ident,'contract':contract,'status':'completed','fold':fold,'outcome':g,'raw_outcome':rg,'metrics':score,'raw_metrics':rs,'metadata':m.metadata(),
           'cache':str(cache.relative_to(REPO)),'prediction_sha256':sha(directory/'predictions.npz'),'train':tr.tolist(),'valid':va.tolist()}
    except Exception:r={'id':ident,'contract':contract,'status':'failed','fold':fold,'error':traceback.format_exc()}
    r.update(started_at=started,completed_at=datetime.now(timezone.utc).isoformat(),cost=time.perf_counter()-t0)
    write(path,r);print('FULL_RESULT',ident,fold,r['status'],r.get('outcome'),round(r['cost'],2),flush=True)
    return r


def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['cache','fit']);ap.add_argument('--fold',required=True);ap.add_argument('--spec');a=ap.parse_args()
    if a.command=='cache':prepare(a.fold)
    elif evaluate(read(a.spec),a.fold)['status']!='completed':raise SystemExit(2)
if __name__=='__main__':main()
