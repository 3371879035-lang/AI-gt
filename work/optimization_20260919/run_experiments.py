"""CPU development experiments. Historical folds are all development, not blind tests."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,time,argparse,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'aic_furnace_solution'))
from features import build_features
from models import fit_model,predict_model,feature_selection,CONFIGS
from core import metrics
from enhanced_features import temporal_bank

DATA=Path('D:/AI+钢铁/初赛数据集')
BASE=dict(kind='cat',loss='MAE',iterations=400,depth=4,history=True)
CASES={
 'original_rate':dict(group='compact',config={**BASE,'target_mode':'rate'}),
 'enhanced_direct':dict(group='enhanced',config=BASE),
 'enhanced_rate':dict(group='enhanced',config={**BASE,'target_mode':'rate'}),
 'enhanced_rate_d6':dict(group='enhanced',config={**BASE,'target_mode':'rate','depth':6,'iterations':600}),
 'enhanced_direct_rmse':dict(group='enhanced',config={**BASE,'loss':'RMSE','depth':5,'iterations':500}),
 'enhanced_rate_recent':dict(group='enhanced',config={**BASE,'target_mode':'rate','half_life_days':45}),
 'enhanced_lgb_mae':dict(group='enhanced',config=dict(kind='lgb',loss='regression_l1',iterations=400,leaves=15,history=True)),
 'enhanced_lgb_rmse':dict(group='enhanced',config=dict(kind='lgb',loss='regression',iterations=400,leaves=15,history=True)),
 'compact_direct':dict(group='compact',config=BASE),
 'compact_rate_recent':dict(group='compact',config={**BASE,'target_mode':'rate','half_life_days':45}),
 'compact_rate_d2':dict(group='compact',config={**BASE,'target_mode':'rate','depth':2,'iterations':700}),
 'enhanced_rate_d2':dict(group='enhanced',config={**BASE,'target_mode':'rate','depth':2,'iterations':700}),
 'timing_rate':dict(group='timing',config={**BASE,'target_mode':'rate'}),
 'timing_direct':dict(group='timing',config=BASE),
 'timing_rate_recent':dict(group='timing',config={**BASE,'target_mode':'rate','half_life_days':45}),
 'dynamics_rate':dict(group='dynamics',config={**BASE,'target_mode':'rate'}),
 'proxy_rate':dict(group='proxy',config={**BASE,'target_mode':'rate'}),
 'proxy_direct':dict(group='proxy',config=BASE),
 'proxy_rate_d2':dict(group='proxy',config={**BASE,'target_mode':'rate','depth':2,'iterations':700}),
}


def prepare():
    folder=HERE/'cache';folder.mkdir(exist_ok=True)
    cache=folder/'features.npz'
    if cache.exists():
        a=np.load(cache);meta=json.loads((folder/'meta.json').read_text());return dict(a),meta
    X,y,t,end,meta=build_features(DATA)
    tr=pd.read_csv(DATA/'train/train_samples.csv',parse_dates=['reference_time'])
    te=pd.read_csv(DATA/'test/test_a_samples.csv',parse_dates=['reference_time'])
    s=pd.concat([tr,te],ignore_index=True)
    op=pd.read_csv(DATA/'train/operation_hourly.csv',parse_dates=['clock'])
    bc=pd.read_csv(DATA/'train/burden_change.csv',parse_dates=['cal_time'])
    ex=temporal_bank(s,op,bc)
    compact=feature_selection(meta['feature_names'],CONFIGS['cat_rate'])
    names=[meta['feature_names'][i] for i in compact]
    arr={'compact':X[:,compact],'enhanced':np.column_stack([X[:,compact],ex.to_numpy()]),'y':y,'t':t,'end':end}
    meta['groups']={'compact':names,'enhanced':names+list(ex)}
    meta['data_hashes']={str(p.relative_to(DATA)):hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.rglob('*.csv')}
    np.savez_compressed(cache,**arr);(folder/'meta.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return arr,meta


def run(cases,months):
    a,meta=prepare();out=HERE/'experiments';out.mkdir(exist_ok=True)
    for group in ['timing','dynamics']:
        names=meta['groups']['enhanced']
        ix=[i for i,n in enumerate(names) if i<len(meta['groups']['compact']) or
            (group=='timing' and (n.startswith(('cycle_','clock_','event_count')) or n in ['event_age_min','event_prev_gap'])) or
            (group=='dynamics' and n.startswith(('dyn_diff','clean_ewm','dyn_zero')))]
        a[group]=a['enhanced'][:,ix];meta['groups'][group]=[names[i] for i in ix]
    if any(CASES[c]['group']=='proxy' for c in cases):
        from opening_proxy import opening_proxy
        s=pd.DataFrame({'reference_time':pd.to_datetime(meta['reference_time']),'spout_no':a['compact'][:,0]})
        proxy=opening_proxy(s);a['proxy']=np.column_stack([a['compact'],proxy.to_numpy()]);meta['groups']['proxy']=meta['groups']['compact']+list(proxy)
    y=a['y'];t=a['t'][:len(y)];end=a['end'];records=[]
    for case in cases:
        spec=CASES[case];names=meta['groups'][spec['group']];X=a[spec['group']]
        for month in months:
            dest=out/f'{case}_{month}.npz';jfile=dest.with_suffix('.json')
            if jfile.exists(): records.append(json.loads(jfile.read_text()));continue
            start=float(np.datetime64(month+'-01','s').astype(np.int64));finish=float((np.datetime64(month,'M')+1).astype('datetime64[s]').astype(np.int64))
            tr=(t<start)&(end<=start);va=(t>=start)&(t<finish)
            print('START',case,month,'features',len(names),flush=True);tick=time.time()
            b=fit_model(X[:len(y)][tr],y[tr],t[tr],names,spec['config'])
            p=predict_model(b,X[:len(y)][va]);truth=y[va]
            np.savez_compressed(dest,ids=np.array(meta['ids'][:len(y)])[va],pred=p,true=truth,indices=np.flatnonzero(va))
            record={'case':case,'month':month,'n_train':int(tr.sum()),'n_valid':int(va.sum()),'feature_count':len(names),'seconds':time.time()-tick,**metrics(truth,p)}
            jfile.write_text(json.dumps(record,indent=2));records.append(record);print(json.dumps(record),flush=True)
    records=[json.loads(p.read_text()) for p in out.glob('*.json')]
    table=pd.DataFrame(records).sort_values(['case','month']);table.to_csv(out/'metrics.csv',index=False)
    print(table.pivot(index='case',columns='month',values='score').round(5).to_string(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',default=list(CASES));p.add_argument('--months',nargs='+',default=['2024-07','2024-08','2024-09','2024-10','2024-11']);args=p.parse_args();run(args.cases,args.months)
