# -*- coding: utf-8 -*-
"""V2 最终版: 基模型(17) + 2个调参CatBoost -> NNLS堆叠 -> 交叉目标二级 -> result.csv"""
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
NEW={}#'cat5':lambda s: CatBoostRegressor(iterations=4000,learning_rate=0.02,depth=5,l2_leaf_reg=3,loss_function='MAE',verbose=0,thread_count=8,random_seed=s,allow_writing_files=False),
     'cat6b':lambda s: CatBoostRegressor(iterations=3000,learning_rate=0.02,depth=6,l2_leaf_reg=3,rsm=1.0,bagging_temperature=0.5,loss_function='MAE',verbose=0,thread_count=8,random_seed=s,allow_writing_files=False)}
for nm,mk in NEW.items():
    oI=np.zeros(n); oT=np.zeros(n)
    for tr,va in splits:
        pI=np.mean([mk(s).fit(X[tr],yI[tr]).predict(X[va]) for s in (0,1)],axis=0)
        pT=np.mean([mk(s).fit(X[tr],yT[tr]).predict(X[va]) for s in (0,1)],axis=0)
        oI[va]=pI; oT[va]=pT
    tI=np.mean([mk(s).fit(X,yI).predict(Xe) for s in (0,1)],axis=0)
    tT=np.mean([mk(s).fit(X,yT).predict(Xe) for s in (0,1)],axis=0)
    mnames.append(nm); PI.append(oI); PT.append(oT); TI.append(tI); TT.append(tT)
    print('  [new] %-6s iron %.5f time %.5f (%.0fs)'%(nm,wm(yI,oI),wm(yT,oT),time.time()-t0),flush=True)
PI=np.array(PI); PT=np.array(PT); TI=np.array(TI); TT=np.array(TT)
def stack_oof(P,y,seed=1):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(X):
        w,_=nnls(np.c_[P[:,tr].T,np.ones(len(tr))],y[tr]); out[va]=np.c_[P[:,va].T,np.ones(len(va))]@w
    return out
sI=stack_oof(PI,yI); sT=stack_oof(PT,yT)
print('  堆叠 OOF: iron %.5f time %.5f -> %.3f 分 (%.0fs)'%(wm(yI,sI),wm(yT,sT),100-50*(wm(yI,sI)+wm(yT,sT)),time.time()-t0),flush=True)
# 交叉目标二级
def cross(Xa,Xb,ya,other_a,other_b,seed=0):
    kf=KFold(5,shuffle=True,random_state=seed); p=np.zeros(len(Xa))
    for tr,va in kf.split(Xa):
        m=lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,
                            subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8,random_state=0)
        m.fit(np.c_[Xa[tr],other_a[tr]],ya[tr]); p[va]=m.predict(np.c_[Xa[va],other_a[va]])
    m=lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,
                        subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8,random_state=0)
    m.fit(np.c_[Xa,other_a],ya); pt=m.predict(np.c_[Xb,other_b])
    return p,pt
cI_i,cI_t=cross(X,Xe,yI,sT,sT_test if False else sT,0) if False else (None,None)
# 需要 sT 的测试版本
def stack_test(P,T):
    w,_=nnls(np.c_[P.T,np.ones(n)],yI if P is PI else yT); return np.c_[T.T,np.ones(len(T.T))]@w
sIi=stack_test(PI,TI); sTt=stack_test(PT,TT)
pI2,tI2=cross(X,Xe,yI,sT,sTt,0)
pT2,tT2=cross(X,Xe,yT,sI,sIi,0)
print('  交叉目标二级 OOF: iron %.5f time %.5f'%(wm(yI,pI2),wm(yT,pT2)),flush=True)
# 一级/二级最优混合
bestI=None
for a in np.arange(0,1.01,0.05):
    v=wm(yI,a*sI+(1-a)*pI2)
    if bestI is None or v<bestI[0]: bestI=(v,a)
bestT=None
for a in np.arange(0,1.01,0.05):
    v=wm(yT,a*sT+(1-a)*pT2)
    if bestT is None or v<bestT[0]: bestT=(v,a)
print('  混合: iron a=%.2f -> %.5f | time a=%.2f -> %.5f'%(bestI[1],bestI[0],bestT[1],bestT[0]),flush=True)
print('  == 最终估计分 %.3f'%(100-50*(bestI[0]+bestT[0])))
# 只用OOF选权重会乐观, 用交叉验证的无偏估计: 对混合权重在折内再选一次
def fair_blend(s1,s2,y):
    kf=KFold(5,shuffle=True,random_state=9); out=np.zeros(n)
    for tr,va in kf.split(X):
        aa=None
        for a in np.arange(0,1.01,0.05):
            v=wm(y[tr],a*s1[tr]+(1-a)*s2[tr])
            if aa is None or v<aa[0]: aa=(v,a)
        out[va]=aa[1]*s1[va]+(1-aa[1])*s2[va]
    return out
fI=fair_blend(sI,pI2,yI); fT=fair_blend(sT,pT2,yT)
print('  无偏混合估计: iron %.5f time %.5f -> %.3f 分'%(wm(yI,fI),wm(yT,fT),100-50*(wm(yI,fI)+wm(yT,fT))))
finalI=bestI[1]*sIi+(1-bestI[1])*tI2
finalT=bestT[1]*sTt+(1-bestT[1])*tT2
finalI=np.maximum(finalI,1.0); finalT=np.maximum(finalT,1.0)
out=pd.DataFrame({'sample_id':e.sample_id.values,'pred_tap_iron':np.round(finalI,6),'pred_tap_time_len':np.round(finalT,6)})
out.to_csv(TE+r'\result.csv',index=False,encoding='utf-8')
out.to_csv(W+r'\v2_final_result.csv',index=False,encoding='utf-8')
print(); print('已写 result.csv',out.shape,'| 顺序一致:',list(out.sample_id)==list(tpl.sample_id))
print(out.describe().T.round(3).to_string())
np.savez(W+r'\v2_final_src.npz',models=np.array(mnames),PI=PI,PT=PT,TI=TI,TT=TT,sI=sI,sT=sT,pI2=pI2,pT2=pT2,yI=yI,yT=yT)

