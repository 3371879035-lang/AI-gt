from __future__ import annotations
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,time,argparse,concurrent.futures
import numpy as np, pandas as pd,joblib
from core import *
ROOT=Path(__file__).resolve().parents[1]

def work(args):
    fold,stage,seed,history=args
    t=time.monotonic();D=read_train(ROOT/'data');tr,va=make_folds(len(D),5,seed)[fold]
    dest=ROOT/'results'/stage/f'fold{fold}';dest.mkdir(parents=True,exist_ok=True)
    m=Anchor(historical=history).fit(D.iloc[tr])
    joblib.dump(m,dest/'anchor.joblib',compress=1)
    pred=m.predict_all(D.iloc[va]);y=D.iloc[va][['tap_iron','tap_time_len']].to_numpy(float)
    np.savez_compressed(dest/'anchors.npz',tr=tr,va=va,y=y,**pred)
    rows=[dict(stage=stage,fold=fold,candidate=n,**metrics(y,p)) for n,p in pred.items()]
    pd.DataFrame(rows).to_csv(dest/'baseline_metrics.csv',index=False)
    return dict(fold=fold,stage=stage,seconds=time.monotonic()-t,pid=os.getpid(),rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',default='screen');p.add_argument('--seed',type=int,default=2026092381);p.add_argument('--workers',type=int,default=4);p.add_argument('--no-history',action='store_true');a=p.parse_args()
    dest=ROOT/'results'/a.stage;dest.mkdir(parents=True,exist_ok=True)
    D=read_train(ROOT/'data');splits=make_folds(len(D),5,a.seed)
    (dest/'splits.json').write_text(json.dumps({'seed':a.seed,'historical_data_exposed':True,'folds':[{'train_ids':D.iloc[t].sample_id.tolist(),'validation_ids':D.iloc[v].sample_id.tolist()} for t,v in splits]}))
    logs=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        fs=[ex.submit(work,(i,a.stage,a.seed,not a.no_history)) for i in range(5)]
        for f in concurrent.futures.as_completed(fs):
            r=f.result();logs.append(r);print(json.dumps(r),flush=True)
    (dest/'baseline_execution.json').write_text(json.dumps(logs,indent=2))
