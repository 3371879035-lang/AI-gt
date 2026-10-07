# -*- coding: utf-8 -*-
"""快速结构探测: (a) 全比值库 (b) 分群专家模型 (c) 简单神经网络"""
import numpy as np, pandas as pd, warnings, itertools, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def LT(): return lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,
                                   subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8)
def cv(F,y):
    p=np.zeros(len(y))
    for tr,va in KFold(5,shuffle=True,random_state=0).split(F):
        p[va]=LT().fit(F[tr],y[tr]).predict(F[va])
    return wm(y,p)
t0=time.time()
print('基线 linear_tree: iron %.5f  time %.5f  (%.0fs)'%(cv(X,yI),cv(X,yT),time.time()-t0),flush=True)
# (a) 全比值库
rat=[]; 
for i,j in itertools.combinations(range(len(C)),2):
    d1=X[:,j]; 
    if np.abs(d1).min()>1e-6: rat.append(X[:,i]/d1)
    if np.abs(X[:,i]).min()>1e-6: rat.append(d1/X[:,i])
R=np.array(rat).T
XR=np.hstack([X,R])
print('全比值库(%d项): iron %.5f  time %.5f  (%.0fs)'%(XR.shape[1],cv(XR,yI),cv(XR,yT),time.time()-t0),flush=True)
# (b) 分群专家
Xs=StandardScaler().fit_transform(X)
for k in [3,5]:
    km=KMeans(n_clusters=k,n_init=10,random_state=0).fit(Xs); lab=km.labels_
    for nm,y in [('iron',yI),('time',yT)]:
        p=np.zeros(len(y))
        for tr,va in KFold(5,shuffle=True,random_state=0).split(X):
            # 训练集内再聚类(避免用验证集信息)
            kk=KMeans(n_clusters=k,n_init=10,random_state=0).fit(Xs[tr]); ltr=kk.labels_
            m=LT().fit(X[tr],y[tr]); p[va]=m.predict(X[va])
            for c in range(k):
                idx=tr[ltr==c]; vv=va[(lab[va]==c)]
                if len(idx)>100 and len(vv)>0:
                    mm=LT().fit(X[idx],y[idx]); p[vv]=mm.predict(X[vv])
        print('  分群专家 k=%d %-5s: %.5f (%.0fs)'%(k,nm,wm(y,p),time.time()-t0),flush=True)
