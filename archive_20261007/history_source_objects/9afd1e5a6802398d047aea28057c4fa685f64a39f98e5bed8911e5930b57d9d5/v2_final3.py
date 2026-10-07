# -*- coding: utf-8 -*-
"""V2 定稿: 20基模型(含bagging) -> NNLS堆叠 -> 交叉目标 -> 混合 -> result.csv"""
import numpy as np, pandas as pd, warnings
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
z=np.load(W+r'\v2_bag_src.npz',allow_pickle=True)
mnames=list(z['models']); PI=z['PI']; PT=z['PT']; TI=z['TI']; TT=z['TT']
print('基模型数:',len(mnames))
def stack_oof(P,y,seed=1):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(X):
        w,_=nnls(np.c_[P[:,tr].T,np.ones(len(tr))],y[tr]); out[va]=np.c_[P[:,va].T,np.ones(len(va))]@w
    return out
sI=stack_oof(PI,yI,1); sT=stack_oof(PT,yT,1)
wI,_=nnls(np.c_[PI.T,np.ones(n)],yI); wT,_=nnls(np.c_[PT.T,np.ones(n)],yT)
print('NNLS堆叠 OOF: iron %.5f  time %.5f  -> %.3f 分'%(wm(yI,sI),wm(yT,sT),100-50*(wm(yI,sI)+wm(yT,sT))))
print('  iron权重:',', '.join('%s=%.3f'%(mnames[k],wI[k]) for k in np.argsort(-wI[:-1])[:6] if wI[k]>1e-4))
print('  time权重:',', '.join('%s=%.3f'%(mnames[k],wT[k]) for k in np.argsort(-wT[:-1])[:6] if wT[k]>1e-4))
def fitL(Xa,ya):
    return lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,
                             subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8,random_state=0).fit(Xa,ya)
sIt=np.c_[TI.T,np.ones(len(TI.T))]@wI; sTt=np.c_[TT.T,np.ones(len(TT.T))]@wT
def cross(ya,other_oof,other_test):
    kf=KFold(5,shuffle=True,random_state=0); p=np.zeros(n)
    for tr,va in kf.split(X):
        m=fitL(np.c_[X[tr],other_oof[tr]],ya[tr]); p[va]=m.predict(np.c_[X[va],other_oof[va]])
    m=fitL(np.c_[X,other_oof],ya); return p,m.predict(np.c_[Xe,other_test])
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
sc=100-50*(wm(yI,fI)+wm(yT,fT))
print('无偏混合估计: iron %.5f time %.5f -> %.3f 分'%(wm(yI,fI),wm(yT,fT),sc))
def best_a(s1,s2,y):
    best=None
    for a in np.arange(0,1.001,0.05):
        v=wm(y,a*s1+(1-a)*s2)
        if best is None or v<best[0]: best=(v,a)
    return best[1]
aI=best_a(sI,pI2,yI); aT=best_a(sT,pT2,yT)
fis=aI*sIt+(1-aI)*tI2; fts=aT*sTt+(1-aT)*tT2
fis=np.maximum(fis,1.0); fts=np.maximum(fts,1.0)
out=pd.DataFrame({'sample_id':e.sample_id.values,'pred_tap_iron':np.round(fis,6),'pred_tap_time_len':np.round(fts,6)})
out.to_csv(TE+r'\result.csv',index=False,encoding='utf-8')
print(); print('已写 result.csv',out.shape,'| 与模板 sample_id 完全一致:',list(out.sample_id)==list(tpl.sample_id))
print('  非负+有限:',bool(np.isfinite(out[["pred_tap_iron","pred_tap_time_len"]].values).all() and (out[["pred_tap_iron","pred_tap_time_len"]]>0).all().all()))
print('  混合权重: iron a=%.2f  time a=%.2f'%(aI,aT))
print(out.describe().T.round(3).to_string())
