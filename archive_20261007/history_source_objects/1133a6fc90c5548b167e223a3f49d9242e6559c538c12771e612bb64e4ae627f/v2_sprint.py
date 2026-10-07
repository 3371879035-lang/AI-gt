# -*- coding: utf-8 -*-
"""V2 冲刺: 5种子bagging + 新异构模型 -> L1堆叠 -> result.csv"""
import numpy as np, pandas as pd, warnings, time, os
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import linprog
from catboost import CatBoostRegressor
import lightgbm as lgb, xgboost as xgb
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); Xe=e[C].values.astype(float)
yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(X)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
z=np.load(W+r'\v2_bag_src.npz',allow_pickle=True)
mnames=list(z['models']); PI=list(z['PI']); PT=list(z['PT']); TI=list(z['teI'] if 'teI' in z else z['TI']); TT=list(z['teT'] if 'teT' in z else z['TT'])
print('已有基模型:',len(mnames),flush=True)
splits=list(KFold(5,shuffle=True,random_state=0).split(X))
CAT5=lambda s: CatBoostRegressor(iterations=2500,learning_rate=0.02,depth=5,l2_leaf_reg=3,loss_function='MAE',verbose=0,thread_count=8,random_seed=s,allow_writing_files=False)
CAT8=lambda s: CatBoostRegressor(iterations=2000,learning_rate=0.03,depth=8,l2_leaf_reg=6,rsm=0.8,loss_function='MAE',verbose=0,thread_count=8,random_seed=s,allow_writing_files=False)
LT=lambda s,d=3,lv=15: lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=lv,max_depth=d,min_child_samples=20,
                                          subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8,random_state=s)
XGB=lambda s: xgb.XGBRegressor(objective='reg:absoluteerror',n_estimators=1500,learning_rate=0.02,max_depth=4,subsample=0.8,
                               colsample_bytree=0.8,reg_lambda=1.0,n_jobs=8,random_state=s)
t0=time.time()
NEW=[('cat5_bag5',CAT5,(0,1,2,3,4),'id'),('lgbm_lt_log_bag5',LT,(0,1,2,3,4),'log'),
     ('cat_d8_bag',CAT8,(0,1),'id'),('lgbm_lt_d4_bag',lambda s:LT(s,d=4,lv=31),(0,1),'id'),('xgb_d4_bag',XGB,(0,1),'id')]
for nm,mk,seeds,tr_ in NEW:
    oI=np.zeros(n); oT=np.zeros(n)
    for tr,va in splits:
        if tr_=='log':
            oI[va]=np.mean([np.exp(mk(s).fit(X[tr],np.log(yI[tr])).predict(X[va])) for s in seeds],axis=0)
            oT[va]=np.mean([np.exp(mk(s).fit(X[tr],np.log(yT[tr])).predict(X[va])) for s in seeds],axis=0)
        else:
            oI[va]=np.mean([mk(s).fit(X[tr],yI[tr]).predict(X[va]) for s in seeds],axis=0)
            oT[va]=np.mean([mk(s).fit(X[tr],yT[tr]).predict(X[va]) for s in seeds],axis=0)
    if tr_=='log':
        tI=np.mean([np.exp(mk(s).fit(X,np.log(yI)).predict(Xe)) for s in seeds],axis=0)
        tT=np.mean([np.exp(mk(s).fit(X,np.log(yT)).predict(Xe)) for s in seeds],axis=0)
    else:
        tI=np.mean([mk(s).fit(X,yI).predict(Xe) for s in seeds],axis=0)
        tT=np.mean([mk(s).fit(X,yT).predict(Xe) for s in seeds],axis=0)
    mnames.append(nm); PI.append(oI); PT.append(oT); TI.append(tI); TT.append(tT)
    print('  [new] %-18s iron %.5f time %.5f (%.0fs)'%(nm,wm(yI,oI),wm(yT,oT),time.time()-t0),flush=True)
PI=np.array(PI); PT=np.array(PT); TI=np.array(TI); TT=np.array(TT)
np.savez(W+r'\v2_sprint_src.npz',models=np.array(mnames),PI=PI,PT=PT,TI=TI,TT=TT,yI=yI,yT=yT)
print('基模型总数:',len(mnames),flush=True)
def fit_l1(P,y):
    k,m=P.shape; c=np.r_[np.zeros(k+1),np.ones(m)]; Pn=P.T
    A=np.vstack([np.hstack([-Pn,-np.ones((m,1)),-np.eye(m)]),np.hstack([Pn,np.ones((m,1)),-np.eye(m)])])
    bb=np.r_[-y,y]; r=linprog(c,A_ub=A,b_ub=bb,bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m,method='highs')
    return r.x[:k],r.x[k]
def cv_l1(P,y,seed=1):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(y):
        w,b=fit_l1(P[:,tr],y[tr]); out[va]=P[:,va].T@w+b
    return out
sI=cv_l1(PI,yI); sT=cv_l1(PT,yT)
print('L1堆叠 OOF: iron %.5f time %.5f -> %.3f 分'%(wm(yI,sI),wm(yT,sT),100-50*(wm(yI,sI)+wm(yT,sT))),flush=True)
wI,bI=fit_l1(PI,yI); wT,bT=fit_l1(PT,yT)
print('iron 权重:',', '.join('%s=%.3f'%(mnames[k],wI[k]) for k in np.argsort(-wI)[:6] if wI[k]>1e-4),flush=True)
print('time 权重:',', '.join('%s=%.3f'%(mnames[k],wT[k]) for k in np.argsort(-wT)[:6] if wT[k]>1e-4),flush=True)
pI=np.maximum(TI.T@wI+bI,1.0); pT=np.maximum(TT.T@wT+bT,1.0)
out=pd.DataFrame({'sample_id':e.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
out.to_csv(TE+r'\result.csv',index=False,encoding='utf-8')
import zipfile
zp=r'D:\AI+钢铁\bf_tap_predict_round2.zip'
if os.path.exists(zp): os.remove(zp)
zz=zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED); zz.write(TE+r'\result.csv','result.csv'); zz.close()
print('已更新提交包:',zp,flush=True)
print(out.describe().T.round(3).to_string(),flush=True)
print('DONE',flush=True)
