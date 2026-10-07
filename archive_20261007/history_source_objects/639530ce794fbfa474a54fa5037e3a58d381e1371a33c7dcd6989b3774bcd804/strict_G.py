# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import lightgbm as lgb
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv').merge(pd.read_csv(R+r'\复赛_train\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','spout_no','tap_iron','tap_time_len')]
X=StandardScaler().fit_transform(d[C].values.astype(float))
YI=d.tap_iron.values.astype(float); YT=d.tap_time_len.values.astype(float); n=len(X)
def std(v): return (v-v.mean())/v.std()
print('='*84,flush=True); print('2) CCA 典型相关(线性多变量) + 置换检验',flush=True)
Z=np.c_[std(YI),std(YT)]
def cca2(X,Z):
    Xc=X-X.mean(0); Zc=Z-Z.mean(0)
    Qx,_=np.linalg.qr(Xc); Qz,_=np.linalg.qr(Zc)
    s=np.linalg.svd(Qx.T@Qz,compute_uv=False); return s[0]**2+s[1]**2
t0=time.time(); obs=cca2(X,Z); rng=np.random.RandomState(1); null=[]
for i in range(300):
    null.append(cca2(X,Z[rng.permutation(n)]))
null=np.array(null)
print('   R2sum=%.5f  零分布 %.5f+-%.5f  p=%.4f  (%.1fs)'%(obs,null.mean(),null.std(),(1+(null>=obs).sum())/(1+len(null)),time.time()-t0),flush=True)
print()
print('='*84,flush=True); print('3) 物理导出量作为目标: CV 检验',flush=True)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def cv_test(yv,name):
    kf=list(KFold(4,shuffle=True,random_state=0).split(X)); oof=np.zeros(n); nv=np.zeros(n)
    for tr,va in kf:
        nv[va]=np.median(yv[tr])
        m=lgb.LGBMRegressor(objective='mae',n_estimators=150,learning_rate=0.06,num_leaves=15,n_jobs=2,verbose=-1,random_state=0).fit(X[tr],yv[tr])
        oof[va]=m.predict(X[va])
    print('   %-28s 常数 %.5f -> GBM %.5f   dScore=%+.4f'%(name,wm(yv,nv),wm(yv,oof),100*0.5*(wm(yv,nv)-wm(yv,oof))),flush=True)
cv_test(YI,'tap_iron')
cv_test(YT,'tap_time_len')
cv_test(YI/YT,'出铁速率 iron/time')
cv_test(YI/YI.mean()*0.5+YT/YT.mean()*0.5,'标准化线性组合(0.5,0.5)')
cv_test(np.log(YI)-np.log(YT),'log(iron)-log(time)')
cv_test(YI*YT,'iron x time')
cv_test(d.fuel_rate.values*YI,'总燃料量 fuel_rate x iron')
cv_test(d.consumption.values*YI,'总矿耗 consumption x iron')
print()
print('='*84,flush=True); print('4) 距离相关 dCor (任意依赖检验) + 置换',flush=True)
def dcor(a,b):
    a=a.reshape(-1,1); b=b.reshape(-1,1)
    A=np.abs(a-a.T); B=np.abs(b-b.T)
    A=A-A.mean(0)[None,:]-A.mean(1)[:,None]+A.mean(); B=B-B.mean(0)[None,:]-B.mean(1)[:,None]+B.mean()
    dcov=np.sqrt(max((A*B).mean(),0)); dvx=np.sqrt((A*A).mean()); dvy=np.sqrt((B*B).mean())
    return dcov/np.sqrt(dvx*dvy+1e-12) if dvx*dvy>0 else 0.0
idx=rng.choice(n,900,replace=False)
for name,v in [('iron',YI),('time',YT),('速率 iron/time',YI/YT)]:
    o=dcor(X[idx],v[idx]); nl=[dcor(X[idx],v[rng.permutation(n)][idx]) for _ in range(60)]
    nl=np.array(nl)
    print('   %-16s dCor=%.4f  零分布 %.4f+-%.4f  p~%.3f'%(name,o,nl.mean(),nl.std(),(1+(nl>=o).sum())/(1+len(nl))),flush=True)
