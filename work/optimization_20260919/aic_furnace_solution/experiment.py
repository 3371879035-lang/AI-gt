"""Chronological development folds. November remains an outer holdout."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,csv,json,time,warnings
from pathlib import Path
import numpy as np
from core import metrics,seconds
from models import CONFIGS,fit_model,predict_model
warnings.filterwarnings('ignore',message='X does not have valid feature names')

def run(cache,out,months,models):
    out=Path(out); out.mkdir(exist_ok=True,parents=True)
    d=np.load(Path(cache)/'features.npz'); meta=json.load(open(Path(cache)/'features.json'))
    X=d['X']; y=d['y']; t=d['t'][:len(y)]; end=d['end']; names=meta['feature_names']
    records=[]
    for month in months:
        start=seconds([month+'-01'])[0]
        m=np.datetime64(month,'M')+np.timedelta64(1,'M'); finish=seconds([str(m)+'-01'])[0]
        tr=(t<start)&(end<=start); va=(t>=start)&(t<finish)
        ids=np.where(va)[0]; np.save(out/f'{month}_ids.npy',ids)
        naive=[]
        sp=X[:,names.index('spout_no')]
        for i in ids:
            pick=tr&(t>=start-28*86400)&(sp[:len(y)]==sp[i])
            if pick.sum()<5: pick=tr
            naive.append(np.median(y[pick],axis=0))
        preds={'naive':np.asarray(naive)}
        for name in models:
            print('START',month,name,int(tr.sum()),int(va.sum()),flush=True)
            tick=time.time(); model=fit_model(X[:len(y)][tr],y[tr],t[tr],names,CONFIGS[name])
            p=predict_model(model,X[:len(y)][va]); elapsed=time.time()-tick
            preds[name]=p
            r=dict(month=month,model=name,n_train=int(tr.sum()),n_valid=int(va.sum()),seconds=round(elapsed,2),**metrics(y[va],p))
            records.append(r); print(json.dumps(r),flush=True)
        records.append(dict(month=month,model='naive',n_train=int(tr.sum()),n_valid=int(va.sum()),seconds=0.,**metrics(y[va],preds['naive'])))
        np.savez_compressed(out/f'{month}_predictions.npz',**preds)
        with (out/'metrics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    return records
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',default='../work');p.add_argument('--out',default='../work/dev');
    p.add_argument('--months',nargs='+',default=['2024-09','2024-10']);p.add_argument('--models',nargs='+',default=list(CONFIGS));a=p.parse_args()
    run(a.cache,a.out,a.months,a.models)
