# -*- coding: utf-8 -*-
"""最终 bagging: 对最强两类模型做多种子平均, 并入堆叠"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import nnls
from catboost import CatBoostRegressor
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); Xe=e[C].values.astype(float)
yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(X)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
z=np.load(W+r'\v2_stack_src.npz',allow_pickle=True)
mnames=list(z['models']); PI=list(z['PI']); PT=list(z['PT']); TI=list(z['TI']); TT=list(z['TT'])
splits=list(KFold(5,shuffle=True,random_state=0).split(X))
t0=time.time()
def lgbm_lt(s):
    return lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,
                             subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8,random_state=s)
def cat5(s):
    return CatBoostRegressor(iterations=2500,learning_rate=0.02,depth=5,l2_leaf_reg=3,loss_function='MAE',verbose=0,thread_count=8,random_seed=s,allow_writing_files=False)
for nm,mk,seeds in [('lgbm_lt_bag',lgbm_lt,(0,1,2)),('cat5_bag',cat5,(0,1,2)),('lgbm_lt_log_bag',None,(0,1,2))]:
    oI=np.zeros(n); oT=np.zeros(n)
    for tr,va in splits:
        if nm=='lgbm_lt_log_bag':
            pI=np.mean([np.exp(lgbm_lt(s).fit(X[tr],np.log(yI[tr])).predict(X[va])) for s in seeds],axis=0)
            pT=np.mean([np.exp(lgbm_lt(s).fit(X[tr],np.log(yT[tr])).predict(X[va])) for s in seeds],axis=0)
        else:
            pI=np.mean([mk(s).fit(X[tr],yI[tr]).predict(X[va]) for s in seeds],axis=0)
            pT=np.mean([mk(s).fit(X[tr],yT[tr]).predict(X[va]) for s in seeds],axis=0)
        oI[va]=pI; oT[va]=pT
    if nm=='lgbm_lt_log_bag':
        tI=np.mean([np.exp(lgbm_lt(s).fit(X,np.log(yI)).predict(Xe)) for s in seeds],axis=0)
        tT=np.mean([np.exp(lgbm_lt(s).fit(X,np.log(yT)).predict(Xe)) for s in seeds],axis=0)
    else:
        tI=np.mean([mk(s).fit(X,yI).predict(Xe) for s in seeds],axis=0)
        tT=np.mean([mk(s).fit(X,yT).predict(Xe) for s in seeds],axis=0)
    mnames.append(nm); PI.append(oI); PT.append(oT); TI.append(tI); TT.append(tT)
    print('  [bag] %-16s iron %.5f time %.5f (%.0fs)'%(nm,wm(yI,oI),wm(yT,oT),time.time()-t0),flush=True)
PI=np.array(PI); PT=np.array(PT); TI=np.array(TI); TT=np.array(TT)
def stack_oof(P,y,seed=1):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(X):
        w,_=nnls(np.c_[P[:,tr].T,np.ones(len(tr))],y[tr]); out[va]=np.c_[P[:,va].T,np.ones(len(va))]@w
    return out
sI=stack_oof(PI,yI,1); sT=stack_oof(PT,yT,1)
print('  堆叠(含bagging) OOF: iron %.5f time %.5f -> %.3f 分'%(wm(yI,sI),wm(yT,sT),100-50*(wm(yI,sI)+wm(yT,sT))))
wI,_=nnls(np.c_[PI.T,np.ones(n)],yI); wT,_=nnls(np.c_[PT.T,np.ones(n)],yT)
print('  iron top权重:',', '.join('%s=%.3f'%(mnames[k],wI[k]) for k in np.argsort(-wI[:-1])[:6] if wI[k]>1e-4))
print('  time top权重:',', '.join('%s=%.3f'%(mnames[k],wT[k]) for k in np.argsort(-wT[:-1])[:6] if wT[k]>1e-4))
sIt=np.c_[TI.T,np.ones(len(TI.T))]@wI; sTt=np.c_[TT.T,np.ones(len(TT.T))]@wT
np.savez(W+r'\v2_bag_src.npz',models=np.array(mnames),PI=PI,PT=PT,TI=TI,TT=TT,sI=sI,sT=sT,sIt=sIt,sTt=sTt,yI=yI,yT=yT)
print('saved',flush=True)

