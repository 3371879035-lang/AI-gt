# -*- coding: utf-8 -*-
"""围绕 E0030(cat_l2 depth5 it2000 lr.02 l2=3) 的精细搜索: 结构/正则/特征集变体"""
import numpy as np, pandas as pd, warnings, time, json, os
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
import dreamrsi_core as R
W=r'D:\AI+钢铁\work'; TR=R.TR
yI=R.yI; yT=R.yT; n=len(yI)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
BASE=dict(model='cat_l2',featset='raw',params=dict(depth=5,it=2000,lr=0.02,l2=3))
CANDS=[]
def add(note,**kw):
    c=json.loads(json.dumps(BASE))
    c['params'].update(kw.get('params',{}))
    for k in ('featset','target','cb'):
        if k in kw: c[k]=kw[k]
    CANDS.append((note,c))
add('depth4 it3000',params=dict(depth=4,it=3000))
add('depth6 it3000',params=dict(depth=6,it=3000))
add('lr0.01 it4000',params=dict(it=4000,lr=0.01))
add('l2=10',params=dict(l2=10))
add('rsm=0.8',params=dict(rsm=0.8))
add('Bernoulli subsample',params=dict(bootstrap_type='Bernoulli',subsample=0.8))
add('Lossguide 32叶',params=dict(grow_policy='Lossguide',max_leaves=32))
add('raw_phys',featset='raw_phys')
add('raw_log',featset='raw_log')
def build(c,seed=0):
    p=c['params']; extra={}
    if 'rsm' in p: extra['rsm']=p['rsm']
    if 'bootstrap_type' in p: extra['bootstrap_type']=p['bootstrap_type']; extra['subsample']=p.get('subsample',0.8)
    if 'grow_policy' in p: extra['grow_policy']=p['grow_policy']; extra['max_leaves']=p.get('max_leaves',31)
    return CatBoostRegressor(iterations=p.get('it',2000),learning_rate=p.get('lr',0.02),depth=p.get('depth',5),
        l2_leaf_reg=p.get('l2',3),loss_function='RMSE',random_seed=seed,verbose=0,thread_count=8,
        allow_writing_files=False,**extra)
print('精细搜索: %d 个候选 (5折CV, 单种子)'%len(CANDS),flush=True)
res=[]; t0=time.time()
for note,c in CANDS:
    F=R.featset(c.get('featset','raw')); oI=np.zeros(n); oT=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(F):
        m=build(c,0).fit(F[tr],yI[tr]); oI[va]=m.predict(F[va])
        m=build(c,0).fit(F[tr],yT[tr]); oT[va]=m.predict(F[va])
    wi,wt=wm(yI,oI),wm(yT,oT); sc=100-50*(wi+wt)
    res.append(dict(note=note,cfg=c,wmape_iron=wi,wmape_time=wt,score=sc))
    print('  %-22s iron %.5f time %.5f -> %.3f  (%.0fs)'%(note,wi,wt,sc,time.time()-t0),flush=True)
res.sort(key=lambda r:-r['score'])
print(); print('Top5:'); 
for r in res[:5]: print('  %.3f  %s'%(r['score'],r['note']))
json.dump(res,open(W+r'\refine_cat.json','w'),ensure_ascii=False,indent=1)
print('DONE',flush=True)
