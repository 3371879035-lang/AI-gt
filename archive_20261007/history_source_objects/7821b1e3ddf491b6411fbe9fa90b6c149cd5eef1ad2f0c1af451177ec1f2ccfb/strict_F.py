# -*- coding: utf-8 -*-
"""公式无关的依赖检验: CCA(线性多变量) + HSIC(核, 任意依赖) + 物理导出量(出铁速率) + 距离相关"""
import numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from sklearn.metrics.pairwise import rbf_kernel, pairwise_distances
from sklearn.preprocessing import StandardScaler
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv').merge(pd.read_csv(R+r'\复赛_train\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','spout_no','tap_iron','tap_time_len')]
X=StandardScaler().fit_transform(d[C].values.astype(float))
YI=d.tap_iron.values.astype(float); YT=d.tap_time_len.values.astype(float)
n=len(X)
# 物理导出量
RATE=YI/YT                          # 出铁速率 t/min
FUEL=FUELTOT=None
def std(v): return (v-v.mean())/v.std()

def hsic_center(K,H=None):
    n=K.shape[0]; H=np.eye(n)-np.ones((n,n))/n
    return H@K@H
def gamma_median(A):
    D=pairwise_distances(A,metric='euclidean'); m=np.median(D[D>0]); return 1.0/(m**2+1e-12)

print('='*86); print('1) HSIC 核独立性检验 (能捕捉任意形式依赖, 不假设任何公式形式)')
print('='*86)
gx=gamma_median(X); Kx=hsic_center(rbf_kernel(X,gamma=gx))
def hsic_test(Yv,label,nperm=500,seed=0):
    rng=np.random.RandomState(seed); Yv=np.asarray(Yv)
    if Yv.ndim==1: Yv=Yv[:,None]
    Ys=StandardScaler().fit_transform(Yv); gy=gamma_median(Ys)
    Ky=hsic_center(rbf_kernel(Ys,gamma=gy)); obs=np.sum(Kx*Ky)/n**2
    null=[]
    for _ in range(nperm):
        p=rng.permutation(n); null.append(np.sum(Kx*Ky[np.ix_(p,p)])/n**2)
    null=np.array(null); pval=(1+(null>=obs).sum())/(1+len(null))
    print('   %-28s HSIC=%.6f  零分布 mean=%.6f sd=%.6f  p=%.4f'%(label,obs,null.mean(),null.std(),pval))
    return obs,pval
t0=time.time()
hsic_test(np.c_[YI,YT],'Y=(iron,time) 联合')
hsic_test(YI,'Y=iron 单独')
hsic_test(YT,'Y=time 单独')
hsic_test(RATE,'Y=出铁速率 iron/time')
hsic_test(YI/YT,  'Y=出铁速率(重复)')
hsic_test(d.fuel_rate.values*YI,'Y=总燃料量=燃料比x铁量')
hsic_test(d.consumption.values*YI,'Y=总矿耗=矿耗x铁量')
print('   用时 %.1f s'%(time.time()-t0))
print()
print('='*86); print('2) 典型相关分析 CCA (线性多变量检验) + 置换检验')
print('='*86)
def cca_stat(X,Z):
    Xc=X-X.mean(0); Zc=Z-Z.mean(0)
    Qx,_=np.linalg.qr(Xc); Qz,_=np.linalg.qr(Zc)
    s=np.linalg.svd(Qx.T@Qz,compute_uv=False)
    return s
Z=np.c_[std(YI),std(YT)]
s=cca_stat(X,Z); print('   典型相关系数: %.4f, %.4f'%(s[0],s[1]))
stat=s[0]**2+s[1]**2
rng=np.random.RandomState(1); null=[]
for _ in range(1000):
    p=rng.permutation(n); ss=cca_stat(X,Z[p]); null.append(ss[0]**2+ss[1]**2)
null=np.array(null); print('   统计量 R2sum=%.5f  零分布 %.5f+-%.5f  p=%.4f'%(stat,null.mean(),null.std(),(1+(null>=stat).sum())/(1+len(null))))
print()
print('='*86); print('3) 物理公式视角: 用"出铁速率"作为目标重新做 CV 检验')
print('='*86)
import lightgbm as lgb
from sklearn.model_selection import KFold
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def cv_test(yv,name):
    kf=list(KFold(4,shuffle=True,random_state=0).split(X)); oof=np.zeros(n); nv=np.zeros(n)
    for tr,va in kf:
        nv[va]=np.median(yv[tr])
        m=lgb.LGBMRegressor(objective='mae',n_estimators=150,learning_rate=0.06,num_leaves=15,n_jobs=2,verbose=-1,random_state=0).fit(X[tr],yv[tr])
        oof[va]=m.predict(X[va])
    print('   %-26s 常数 WMAPE=%.5f  GBM WMAPE=%.5f  dScore=%+.4f'%(name,wm(yv,nv),wm(yv,oof),100*0.5*(wm(yv,nv)-wm(yv,oof))))
cv_test(YI,'tap_iron')
cv_test(YT,'tap_time_len')
cv_test(RATE,'出铁速率 iron/time')
cv_test(std(YI)/std(YT),'标准化速率')
cv_test(d.fuel_rate.values,'fuel_rate(特征自身)')
