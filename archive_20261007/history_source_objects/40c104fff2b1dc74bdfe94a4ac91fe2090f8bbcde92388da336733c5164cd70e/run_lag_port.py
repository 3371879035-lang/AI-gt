"""CPU probe: delayed blocks and port-specific duration models."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from run_experiments import prepare
from core import metrics
from lag_blocks import lag_blocks
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'lag_port';OUT.mkdir(exist_ok=True)
PARAM=dict(iterations=500,depth=4,learning_rate=.035,loss_function='MAE',
           l2_leaf_reg=10,random_strength=.5,thread_count=4,random_seed=42,
           verbose=False,allow_writing_files=False)

def run():
    a,meta=prepare();y=a['y'];t=a['t'][:len(y)];end=a['end']
    names=meta['groups']['compact'];compact=a['compact'][:len(y)]
    port=compact[:,names.index('spout_no')] if 'spout_no' in names else compact[:,0]
    samples=pd.read_csv('D:/AI+钢铁/初赛数据集/train/train_samples.csv')
    assert np.array_equal(port,samples.spout_no.to_numpy())
    cache=OUT/'blocks.npy'
    if cache.exists():blocks=np.load(cache)
    else:
        op=pd.read_csv('D:/AI+钢铁/初赛数据集/train/operation_hourly.csv',parse_dates=['clock'])
        frame=lag_blocks(pd.to_datetime(samples.reference_time),op)
        blocks=frame.to_numpy();np.save(cache,blocks)
        (OUT/'feature_names.json').write_text(json.dumps(list(frame)),encoding='utf-8')
    enriched=np.column_stack([compact,blocks])
    basehist=compact[:,names.index('hist_same_28d_time_median')]
    basehist=np.where(np.isfinite(basehist),basehist,125.)
    records=[]
    for case in ['lag_pooled','compact_port','lag_port','lag_residual','lag_recent120']:
        X=compact if case=='compact_port' else enriched
        for month in ['2024-07','2024-08','2024-09','2024-10','2024-11']:
            path=OUT/f'{case}_{month}.json'
            if path.exists():records.append(json.loads(path.read_text()));continue
            tick=time.time();start=np.datetime64(month+'-01','s').astype(np.int64)
            finish=(np.datetime64(month,'M')+1).astype('datetime64[s]').astype(np.int64)
            tr=(t<start)&(end<=start);va=(t>=start)&(t<finish)
            if case=='lag_recent120':tr &= t>=start-120*86400
            assert t[tr].max()<t[va].min() and end[tr].max()<=start
            print('START',case,month,flush=True)
            pred_time=np.zeros(va.sum()); target=y[:,1].copy()
            if case=='lag_residual':target-=basehist
            for k in ([1,2] if case in ['compact_port','lag_port'] else [None]):
                train=tr if k is None else tr&(port==k)
                valid=np.ones(va.sum(),dtype=bool) if k is None else port[va]==k
                model=CatBoostRegressor(**PARAM).fit(X[train],target[train])
                pred_time[valid]=model.predict(X[va][valid])
            if case=='lag_residual':pred_time+=basehist[va]
            baseline=np.load(ROOT/'experiments'/f'original_rate_{month}.npz')
            assert np.array_equal(baseline['indices'],np.flatnonzero(va))
            pred=baseline['pred'].copy();pred[:,1]=np.maximum(pred_time,1)
            pred[:,0]=baseline['pred'][:,0]/baseline['pred'][:,1]*pred[:,1]
            row=dict(case=case,month=month,n_train=int(tr.sum()),n_valid=int(va.sum()),
                n_features=X.shape[1],seconds=time.time()-tick,baseline=metrics(y[va],baseline['pred'])['score'],**metrics(y[va],pred))
            np.savez_compressed(path.with_suffix('.npz'),true=y[va],pred=pred,indices=np.flatnonzero(va))
            path.write_text(json.dumps(row,indent=2));records.append(row);print(json.dumps(row),flush=True)
    df=pd.DataFrame(records);df.to_csv(OUT/'scores.csv',index=False)
    print(df.pivot(index='case',columns='month',values='score').to_string(),flush=True)

if __name__=='__main__':run()
