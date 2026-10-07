# -*- coding: utf-8 -*-
"""V2: 元模型堆叠 (GBM on 基模型OOF + 原始特征) + 多种子"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
import lightgbm as lgb
from catboost import CatBoostRegressor
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
Xr=d[C].values.astype(float); Xre=e[C].values.astype(float)
yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(Xr)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
z=np.load(W+r'\v2_stack_src.npz',allow_pickle=True)
mnames=list(z['models']); PI=z['PI']; PT=z['PT']; TI=z['TI']; TT=z['TT']
print('基模型:',len(mnames))
def meta_cv(M,y,seed,params,rounds=1200):
    kf=KFold(5,shuffle=True,random_state=seed); pred=np.zeros(len(y))
    for tr,va in kf.split(M):
        m=lgb.LGBMRegressor(**params).fit(M[tr],y[tr]); pred[va]=m.predict(M[va])
    return pred
P={'objective':'l2','n_estimators':1200,'learning_rate':0.02,'num_leaves':7,'max_depth':3,'min_child_samples':40,
   'subsample':0.8,'colsample_bytree':0.7,'reg_lambda':1.0,'verbose':-1,'n_jobs':8,'random_state':0}
print(); print('--- 元模型对比 (5折CV, 多种子) ---')
resI={}; resT={}
def ev(nm,M,y,store):
    v=[]; preds=None
    for s in [1,2,3]:
        p=meta_cv(M,y,s,P); v.append(wm(y,p)); preds=p
    store[nm]=(np.mean(v),preds)
    print('   %-22s WMAPE %.5f (种子间 %s)'%(nm,np.mean(v),'/'.join('%.5f'%x for x in v)),flush=True)
ev('stack-only (基模型预测)',np.c_[PI.T],yI,resI); ev('stack+rfeatures',np.c_[PI.T,Xr],yI,resI)
ev('stack-only (基模型预测)',np.c_[PT.T],yT,resT); ev('stack+rfeatures',np.c_[PT.T,Xr],yT,resT)
bestI=min(resI,key=lambda k:resI[k][0]); bestT=min(resT,key=lambda k:resT[k][0])
print(); print('  最优 iron 元模型: %s %.5f'%(bestI,resI[bestI][0]))
print('  最优 time 元模型: %s %.5f'%(bestT,resT[bestT][0]))
print('  组合估计分 %.3f'%(100-50*(resI[bestI][0]+resT[bestT][0])))
# 最终: 用全部OOF训练元模型, 预测测试
def final(M,Mt,y,seed,params=P):
    ps=[]
    for s in range(5):
        pp=dict(params); pp['random_state']=s
        m=lgb.LGBMRegressor(**pp).fit(M,y); ps.append(m.predict(Mt))
    return np.mean(ps,axis=0)
Mi=np.c_[PI.T,Xr] if 'rf' in bestI else np.c_[PI.T]
Mt=np.c_[TI.T,Xre] if 'rf' in bestI else np.c_[TI.T]
pI=final(Mi,Mt,yI,0)
Mt_=np.c_[TT.T,Xre] if 'rf' in bestT else np.c_[TT.T]
pT=final(np.c_[PT.T,Xr],Mt_,yT,0)
pI=np.maximum(pI,1.0); pT=np.maximum(pT,1.0)
out=pd.DataFrame({'sample_id':e.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
out.to_csv(TE+r'\result_meta.csv',index=False,encoding='utf-8')
print(); print('已写 result_meta.csv',out.shape,'| 顺序一致:',list(out.sample_id)==list(tpl.sample_id))
print(out.describe().T.round(3).to_string())
