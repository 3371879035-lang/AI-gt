"""Exploratory regime probe. Fixed cut points; validation targets never gate experts."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import json, time
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from run_experiments import prepare
from core import metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'duration_regimes'; OUT.mkdir(exist_ok=True)
PARAM=dict(iterations=400,depth=4,learning_rate=.035,l2_leaf_reg=10,
           random_strength=.5,thread_count=4,random_seed=42,verbose=False,allow_writing_files=False)

def mixture_median(values, labels, probabilities):
    order=np.argsort(values)
    sorted_values=values[order]
    counts=np.bincount(labels,minlength=3)
    assert (counts>0).all()
    weights=probabilities[:,labels[order]]/counts[labels[order]]
    cdf=np.cumsum(weights,axis=1)
    return sorted_values[(cdf>=.5).argmax(axis=1)]

def run():
    a,meta=prepare(); y=a['y']; t=a['t'][:len(y)]; end=a['end']
    rows=[]
    for group in ['compact','enhanced']:
        X=a[group][:len(y)]
        for month in ['2024-07','2024-08','2024-09','2024-10','2024-11']:
            dest=OUT/f'{group}_{month}.json'
            if dest.exists(): rows.append(json.loads(dest.read_text())); continue
            tick=time.time(); start=np.datetime64(month+'-01','s').astype(np.int64)
            finish=(np.datetime64(month,'M')+1).astype('datetime64[s]').astype(np.int64)
            tr=(t<start)&(end<=start); va=(t>=start)&(t<finish)
            assert t[tr].max()<t[va].min() and end[tr].max()<=start
            labels=np.digitize(y[tr,1],[100,140]); truth=np.digitize(y[va,1],[100,140])
            print('START',group,month,flush=True)
            classifier=CatBoostClassifier(**PARAM,loss_function='MultiClass').fit(X[tr],labels)
            prob=classifier.predict_proba(X[va])
            assert np.array_equal(classifier.classes_,[0,1,2])
            constant=np.tile(np.bincount(labels,minlength=3)/len(labels),(va.sum(),1))
            original=np.load(ROOT/'experiments'/f'original_rate_{month}.npz')
            assert np.array_equal(original['indices'],np.flatnonzero(va))
            base=original['pred']; predictions={}
            durations={'distribution_median':mixture_median(y[tr,1],labels,prob)}
            experts=[]
            for k in range(3):
                sel=labels==k
                model=CatBoostRegressor(**PARAM,loss_function='MAE').fit(X[tr][sel],y[tr,1][sel])
                experts.append(model.predict(X[va]))
            expert=np.column_stack(experts)
            durations['expert_soft_mean']=(expert*prob).sum(axis=1)
            # Weighted median is aligned with absolute-error scoring.
            order=np.argsort(expert,axis=1)
            sorted_expert=np.take_along_axis(expert,order,axis=1)
            cdf=np.cumsum(np.take_along_axis(prob,order,axis=1),axis=1)
            durations['expert_soft_median']=sorted_expert[np.arange(len(expert)),(cdf>=.5).argmax(axis=1)]
            results={}
            for name,duration in durations.items():
                pred=base.copy(); pred[:,1]=np.maximum(duration,1)
                pred[:,0]=base[:,0]/base[:,1]*pred[:,1]
                assert np.isfinite(pred).all() and (pred>0).all()
                predictions[name]=pred;results[name]=metrics(y[va],pred)
            row=dict(group=group,month=month,n_train=int(tr.sum()),n_valid=int(va.sum()),
                seconds=time.time()-tick,baseline=metrics(y[va],base),
                classifier=dict(balanced_accuracy=float(balanced_accuracy_score(truth,prob.argmax(1))),
                    logloss=float(log_loss(truth,prob,labels=[0,1,2])),
                    constant_logloss=float(log_loss(truth,constant,labels=[0,1,2])),
                    macro_auc=float(roc_auc_score(truth,prob,multi_class='ovr',labels=[0,1,2]))),results=results)
            np.savez_compressed(dest.with_suffix('.npz'),indices=np.flatnonzero(va),true=y[va],prob=prob,**predictions)
            dest.write_text(json.dumps(row,indent=2),encoding='utf-8'); rows.append(row)
            print(json.dumps(row),flush=True)
    (OUT/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')

if __name__=='__main__': run()
