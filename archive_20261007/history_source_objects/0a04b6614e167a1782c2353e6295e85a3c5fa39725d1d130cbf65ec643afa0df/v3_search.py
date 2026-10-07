# -*- coding: utf-8 -*-
"""V3 优化: (1) LightGBM/CatBoost 随机搜索(4折筛选) (2) 最优配置3种子bagging(5折) -> 保存OOF+测试预测"""
import numpy as np, pandas as pd, warnings, time, json, os
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
import lightgbm as lgb
from catboost import CatBoostRegressor
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); Xe=e[C].values.astype(float)
yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(X)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
rng=np.random.RandomState(2026)
kf4=list(KFold(4,shuffle=True,random_state=0).split(X))
res=[]
t0=time.time()
NC=int(os.environ.get('NC','14'))
print('LightGBM 随机搜索 %d 组 (4折筛选)'%NC,flush=True)
for i in range(NC):
    cfg=dict(objective=rng.choice(['l2','mae']),
             n_estimators=int(rng.choice([800,1500,2500])),
             learning_rate=float(rng.choice([0.02,0.03,0.05])),
             num_leaves=int(rng.choice([7,15,31,63])),
             max_depth=int(rng.choice([2,3,4,6])),
             min_child_samples=int(rng.choice([10,20,40,80])),
             subsample=float(rng.choice([0.7,0.8,0.9,1.0])),
             colsample_bytree=float(rng.choice([0.5,0.7,0.9,1.0])),
             reg_lambda=float(rng.choice([0.0,1.0,5.0,20.0])),
             linear_tree=bool(rng.choice([True,False])),
             verbose=-1,n_jobs=8,random_state=0)
    ws=[]
    for tgt,yv in [('I',yI),('T',yT)]:
        p=np.zeros(n)
        for tr,va in kf4:
            m=lgb.LGBMRegressor(**cfg).fit(X[tr],yv[tr]); p[va]=m.predict(X[va])
        ws.append(wm(yv,p))
    res.append(dict(family='lgbm',cfg={k:(v if not isinstance(v,np.generic) else v.item()) for k,v in cfg.items()},wI=ws[0],wT=ws[1],s=ws[0]+ws[1]))
    print('  [%2d] i %.5f t %.5f sum %.5f  lt=%s d=%d lv=%d lr=%.2f  %.0fs'%(i+1,ws[0],ws[1],ws[0]+ws[1],cfg['linear_tree'],cfg['max_depth'],cfg['num_leaves'],cfg['learning_rate'],time.time()-t0),flush=True)
NCAT=int(os.environ.get('NCAT','8'))
print('CatBoost 随机搜索 %d 组 (4折筛选)'%NCAT,flush=True)
for i in range(NCAT):
    cfg=dict(iterations=int(rng.choice([1500,2500,3500])),
             learning_rate=float(rng.choice([0.02,0.03,0.05])),
             depth=int(rng.choice([4,5,6,7])),
             l2_leaf_reg=float(rng.choice([1,3,10])),
             rsm=float(rng.choice([0.6,0.8,1.0])),
             bagging_temperature=float(rng.choice([0.0,0.5,1.0])),
             loss_function=str(rng.choice(['MAE','RMSE'])),
             min_data_in_leaf=int(rng.choice([1,20,50])),
             verbose=0,thread_count=8,random_seed=0,allow_writing_files=False)
    ws=[]
    for tgt,yv in [('I',yI),('T',yT)]:
        p=np.zeros(n)
        for tr,va in kf4:
            m=CatBoostRegressor(**cfg).fit(X[tr],yv[tr]); p[va]=m.predict(X[va])
        ws.append(wm(yv,p))
    res.append(dict(family='cat',cfg={k:(v if not isinstance(v,np.generic) else v.item()) for k,v in cfg.items()},wI=ws[0],wT=ws[1],s=ws[0]+ws[1]))
    print('  [%d] i %.5f t %.5f sum %.5f  d=%d lr=%.2f loss=%s  %.0fs'%(i+1,ws[0],ws[1],ws[0]+ws[1],cfg['depth'],cfg['learning_rate'],cfg['loss_function'],time.time()-t0),flush=True)
json.dump(res,open(W+r'\v3_search.json','w'),indent=1)
res.sort(key=lambda r:r['s'])
print(); print('=== 4折筛选 Top8 ===')
for r in res[:8]:
    print('  %-5s sum %.5f (i %.5f t %.5f) %s'%(r['family'],r['s'],r['wI'],r['wT'],{k:v for k,v in r['cfg'].items() if k not in ('verbose','n_jobs','thread_count','random_seed','allow_writing_files','loss_function')}),flush=True)
