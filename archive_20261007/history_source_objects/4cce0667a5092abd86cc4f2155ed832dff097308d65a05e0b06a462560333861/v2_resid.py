# -*- coding: utf-8 -*-
"""V2: 堆叠残差 vs 导出特征库 (找缺失结构) + PCA维度检验"""
import numpy as np, pandas as pd, warnings, itertools
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); yI=d.tap_iron.values.astype(float); n=len(X)
z=np.load(W+r'\v2_stack_src.npz',allow_pickle=True)
mnames=list(z['models']); PI=z['PI']
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
# 线性堆叠 OOF
from scipy.optimize import nnls
kf=KFold(5,shuffle=True,random_state=1); ps=np.zeros(n)
for tr,va in kf.split(X):
    w,_=nnls(np.c_[PI[:,tr].T,np.ones(len(tr))],yI[tr]); ps[va]=np.c_[PI[:,va].T,np.ones(len(va))]@w
r=yI-ps
print('堆叠 iron OOF WMAPE %.5f  残差 std %.2f'%(wm(yI,ps),r.std()))
print()
print('--- 残差与导出特征的相关 (Top15) ---')
lib=[];names=[]
for i,j in itertools.combinations(range(len(C)),2):
    lib.append(X[:,i]*X[:,j]); names.append('%s*%s'%(C[i],C[j]))
for i,j in itertools.combinations(range(len(C)),2):
    if np.abs(X[:,j]).min()>1e-6:
        lib.append(X[:,i]/X[:,j]); names.append('%s/%s'%(C[i],C[j]))
for i in range(len(C)):
    lib.append(X[:,i]**2); names.append('%s^2'%C[i])
    lib.append(np.log(np.clip(X[:,i],1e-6,None))); names.append('log(%s)'%C[i])
L=np.array(lib).T
c=np.array([np.corrcoef(L[:,k],r)[0,1] for k in range(L.shape[1])])
o=np.argsort(-np.abs(c))[:15]
for k in o: print('   %-34s corr=%+.4f'%(names[k],c[k]))
print('   最大|corr|=%.4f  (n=%d, 抽样标准误 %.4f)'%(np.abs(c).max(),n,1/np.sqrt(n)))
print()
print('--- PCA + GBM 检验 ---')
Xs=StandardScaler().fit_transform(X); pca=PCA().fit(Xs); Z=pca.transform(Xs)
print('   累计方差: '+' '.join('%d:%.2f'%(i+1,v) for i,v in enumerate(pca.explained_variance_ratio_[:8].cumsum())))
for k in [3,5,8,12,21]:
    p=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(X):
        m=lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,verbose=-1,n_jobs=8).fit(Z[tr,:k],yI[tr]); p[va]=m.predict(Z[va,:k])
    print('   PCA前%2d维 -> iron WMAPE %.5f'%(k,wm(yI,p)),flush=True)
print()
print('--- 特征重要性 Top10 (CatBoost已训? 用LGBM代替) ---')
imp=[]
for tr,va in KFold(5,shuffle=True,random_state=0).split(X):
    m=lgb.LGBMRegressor(objective='l2',n_estimators=800,learning_rate=0.03,num_leaves=31,verbose=-1,n_jobs=8).fit(X[tr],yI[tr])
    imp.append(m.feature_importances_)
imp=np.mean(imp,axis=0); srt=np.argsort(-imp)
print('   '+', '.join('%s(%d)'%(C[k],imp[k]) for k in srt[:10]))
