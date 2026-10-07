# -*- coding: utf-8 -*-
"""V2 最终: 加入 lgbm_linear_tree / CatBoost 调参版 -> 交叉验证堆叠 -> 生成 result.csv"""
import numpy as np, pandas as pd, warnings, time, json
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import nnls, minimize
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
z=np.load(W+r'\v2_ens.npz',allow_pickle=True)
mnames=list(z['models']); oofI=list(z['oofI']); oofT=list(z['oofT']); teI=list(z['teI']); teT=list(z['teT'])
splits=list(KFold(5,shuffle=True,random_state=0).split(X))
t0=time.time()
new={'lgbm_lt':  lambda: lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,linear_tree=True,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,n_jobs=8,random_state=0),
     'catbest':  lambda: CatBoostRegressor(iterations=2500,learning_rate=0.03,depth=6,l2_leaf_reg=3,loss_function='MAE',verbose=0,thread_count=8,random_seed=0,allow_writing_files=False)}
for nm,mk in new.items():
    oI=np.zeros(n); oT=np.zeros(n)
    for tr,va in splits:
        m=mk().fit(X[tr],yI[tr]); oI[va]=m.predict(X[va])
        m=mk().fit(X[tr],yT[tr]); oT[va]=m.predict(X[va])
    tI=mk().fit(X,yI).predict(Xe); tT=mk().fit(X,yT).predict(Xe)
    mnames.append(nm); oofI.append(oI); oofT.append(oT); teI.append(tI); teT.append(tT)
    print('  [new] %-9s iron %.5f time %.5f (%.0fs)'%(nm,wm(yI,oI),wm(yT,oT),time.time()-t0),flush=True)
PI=np.array(oofI); PT=np.array(oofT); TI=np.array(teI); TT=np.array(teT)
np.savez(W+r'\v2_stack_src.npz',models=np.array(mnames),PI=PI,PT=PT,TI=TI,TT=TT,yI=yI,yT=yT,sid=e.sample_id.values)
print('模型数:',len(mnames))
def fit_w(P,y,idx=None):
    A=np.c_[P.T, np.ones(len(y))] if idx is None else np.c_[P[:,idx].T, np.ones(len(y))]
    w,_=nnls(A,y); return w
def stack_cv(P,y,seed=1):
    kf=KFold(5,shuffle=True,random_state=seed); pred=np.zeros(len(y))
    for tr,va in kf.split(P.T):
        w=fit_w(P[:,tr],y[tr]); pred[va]=np.c_[P[:,va].T,np.ones(len(va))]@w
    return pred
print(); print('--- 堆叠 (NNLS 权重, 5折交叉验证估计) ---')
for nm,yv,P in [('iron',yI,PI),('time',yT,PT)]:
    single=[wm(yv,P[k]) for k in range(len(mnames))]
    bi=int(np.argmin(single)); ps=stack_cv(P,yv)
    print('  %s: 最佳单模型 %s %.5f | 堆叠 OOF %.5f  (提升 %.5f)'%(nm,mnames[bi],single[bi],wm(yv,ps),single[bi]-wm(yv,ps)),flush=True)
    if nm=='iron': psI=ps
    else: psT=ps
print('  堆叠合计估计分 %.3f'%(100-50*(wm(yI,psI)+wm(yT,psT))))
wi=fit_w(PI,yI); wt=fit_w(PT,yT)
print(); print('  iron 权重:',', '.join('%s=%.3f'%(mnames[k],wi[k]) for k in np.argsort(-wi[:-1])[:8] if wi[k]>1e-4),'b=%.2f'%wi[-1])
print('  time 权重:',', '.join('%s=%.3f'%(mnames[k],wt[k]) for k in np.argsort(-wt[:-1])[:8] if wt[k]>1e-4),'b=%.2f'%wt[-1])
pI=np.c_[TI.T,np.ones(len(TI.T))]@wi; pT=np.c_[TT.T,np.ones(len(TT.T))]@wt
pI=np.maximum(pI,1.0); pT=np.maximum(pT,1.0)
out=pd.DataFrame({'sample_id':e.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
out.to_csv(TE+r'\result.csv',index=False,encoding='utf-8')
print(); print('已写',TE+r'\result.csv',out.shape,'| sample_id 与模板一致:',list(out.sample_id)==list(tpl.sample_id))
print(out.describe().T.round(3).to_string())
