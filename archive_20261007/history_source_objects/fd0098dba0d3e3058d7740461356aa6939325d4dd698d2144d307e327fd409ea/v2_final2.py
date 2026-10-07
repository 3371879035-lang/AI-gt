# -*- coding: utf-8 -*-
"""V2 最终版 (修复): 17基模型 -> NNLS堆叠 -> 交叉目标二级 -> 混合 -> result.csv"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import nnls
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
mnames=list(z['models']); PI=z['PI']; PT=z['PT']; TI=z['TI']; TT=z['TT']
print('基模型数:',len(mnames))
def stack_oof(P,y,seed):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(X):
        w,_=nnls(np.c_[P[:,tr].T,np.ones(len(tr))],y[tr]); out[va]=np.c_[P[:,va].T,np.ones(len(va))]@w
    return out
sI=stack_oof(PI,yI,1); sT=stack_oof(PT,yT,1)
print('堆叠 OOF: iron %.5f  time %.5f  -> %.3f 分'%(wm(yI,sI),wm(yT,sT),100-50*(wm(yI,sI)+wm(yT,sT))))
wI,_=nnls(np.c_[PI.T,np.ones(n)],yI); wT,_=nnls(np.c_[PT.T,np.ones(n)],yT)
sIt=np.c_[TI.T,np.ones(len(TI.T))]@wI; sTt=np.c_[TT.T,np.ones(len(TT.T))]@wT
print('iron 权重:',', '.join('%s=%.3f'%(mnames[k],wI[k]) for k in np.argsort(-wI[:-1])[:6] if wI[k]>1e-4))
print('time 权重:',', '.join('%s=%.3f'%(mnames[k],wT[k]) for k in np.argsort(-wT[:-1])[:6] if wT[k]>1e-4))
G=lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,
                    subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8,random_state=0)
def cross(ya,other_oof,other_test,seed=0):
    kf=KFold(5,shuffle=True,random_state=seed); p=np.zeros(n)
    for tr,va in kf.split(X):
        m=lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,
                            subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8,random_state=0)
        m.fit(np.c_[X[tr],other_oof[tr]],ya[tr]); p[va]=m.predict(np.c_[X[va],other_oof[va]])
    m=lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,
                        subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8,random_state=0)
    m.fit(np.c_[X,other_oof],ya); return p,m.predict(np.c_[Xe,other_test])
pI2,tI2=cross(yI,sT,sTt); pT2,tT2=cross(yT,sI,sIt)
print('交叉目标二级: iron %.5f  time %.5f'%(wm(yI,pI2),wm(yT,pT2)))
def fair_blend(s1,s2,y,seed=9):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(X):
        best=None
        for a in np.arange(0,1.001,0.05):
            v=wm(y[tr],a*s1[tr]+(1-a)*s2[tr])
            if best is None or v<best[0]: best=(v,a)
        out[va]=best[1]*s1[va]+(1-best[1])*s2[va]
    return out
fI=fair_blend(sI,pI2,yI); fT=fair_blend(sT,pT2,yT)
print('无偏混合(折内选权重): iron %.5f  time %.5f  -> %.3f 分'%(wm(yI,fI),wm(yT,fT),100-50*(wm(yI,fI)+wm(yT,fT))))
# 用全OOF确定最终权重
def best_a(s1,s2,y):
    best=None
    for a in np.arange(0,1.001,0.05):
        v=wm(y,a*s1+(1-a)*s2)
        if best is None or v<best[0]: best=(v,a)
    return best[1],best[0]
aI,vI=best_a(sI,pI2,yI); aT,vT=best_a(sT,pT2,yT)
print('最终权重: iron a=%.2f (%.5f)  time a=%.2f (%.5f)'%(aI,vI,aT,vT))
fI_test=aI*sIt+(1-aI)*tI2; fT_test=aT*sTt+(1-aT)*tT2
fI_test=np.maximum(fI_test,1.0); fT_test=np.maximum(fT_test,1.0)
out=pd.DataFrame({'sample_id':e.sample_id.values,'pred_tap_iron':np.round(fI_test,6),'pred_tap_time_len':np.round(fT_test,6)})
out.to_csv(TE+r'\result.csv',index=False,encoding='utf-8')
out.to_csv(W+r'\v2_final_result.csv',index=False,encoding='utf-8')
print(); print('已写',TE+r'\result.csv',out.shape,'| 与模板顺序一致:',list(out.sample_id)==list(tpl.sample_id))
print('  非负有限:',bool((out[['pred_tap_iron','pred_tap_time_len']]>=0).all().all() and np.isfinite(out[['pred_tap_iron','pred_tap_time_len']].values).all()))
print(out.describe().T.round(3).to_string())
np.savez(W+r'\v2_final_src.npz',yI=yI,yT=yT,sI=sI,sT=sT,pI2=pI2,pT2=pT2,fI=fI,fT=fT)
