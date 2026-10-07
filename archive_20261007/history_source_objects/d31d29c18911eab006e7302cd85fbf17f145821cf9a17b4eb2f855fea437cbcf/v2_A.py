# -*- coding: utf-8 -*-
"""V2 数据复测 - 第一轮: 基本统计 / 相关性 / 物理导出量 / CCA / HSIC / S0"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel, pairwise_distances
pd.set_option('display.width',220)
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'
tr=pd.read_csv(TR+r'\train_samples.csv'); tf=pd.read_csv(TR+r'\train_features.csv')
te=pd.read_csv(TE+r'\test_samples(1).csv'); ef=pd.read_csv(TE+r'\test_features(1).csv')
print('train_samples',tr.shape,'train_features',tf.shape,'| test_samples',te.shape,'test_features',ef.shape)
print('一对一:',set(tr.sample_id)==set(tf.sample_id), set(te.sample_id)==set(ef.sample_id))
d=tr.merge(tf,on='sample_id'); e=te.merge(ef,on='sample_id',suffixes=('','_f'))
C=[c for c in tf.columns if c!='sample_id']
print('数值特征数:',len(C)); print('缺失:',d[C].isna().sum().sum(),e[C].isna().sum().sum())
print()
print('--- 标签分布 (V2) ---')
print(d[['tap_iron','tap_time_len']].describe().T.round(4).to_string())
print('iron-time 相关: %.4f'%d[['tap_iron','tap_time_len']].corr().iloc[0,1])
print()
print('--- 各特征与标签的相关系数 (V2) ---')
ci=d[C+['tap_iron','tap_time_len']].corr()
print(pd.DataFrame({'iron':ci.loc[C,'tap_iron'],'time':ci.loc[C,'tap_time_len']}).round(4).sort_values('iron',key=abs,ascending=False).to_string())
mI=ci.loc[C,'tap_iron'].abs().max(); mT=ci.loc[C,'tap_time_len'].abs().max()
print('最大 |corr|: iron %.4f  time %.4f   (n=2754, 抽样标准误约 %.4f)'%(mI,mT,1/np.sqrt(len(d))))
print()
YI=d.tap_iron.values.astype(float); YT=d.tap_time_len.values.astype(float); n=len(d)
X=StandardScaler().fit_transform(d[C].values.astype(float))
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
print('--- S0 (V2 训练标签最佳常数) ---')
cI,cT=np.median(YI),np.median(YT)
rI=np.abs(YI-cI).sum()/YI.sum(); rT=np.abs(YT-cT).sum()/YT.sum()
print('  c_I=%.6f c_T=%.6f  rI=%.6f rT=%.6f  S0=%.6f'%(cI,cT,rI,rT,100*(1-0.5*rI-0.5*rT)))
rng=np.random.RandomState(11); idx=rng.randint(0,n,size=(8000,322))
yI=YI[idx]; yT=YT[idx]
s=100*(1-0.5*np.abs(yI-cI).sum(1)/yI.sum(1)-0.5*np.abs(yT-cT).sum(1)/yT.sum(1))
print('  322条自助: 期望 %.4f SD %.4f 95%%区间 [%.3f, %.3f]  P(S>=85)=%.4f'%(s.mean(),s.std(),np.percentile(s,2.5),np.percentile(s,97.5),(s>=85).mean()))
print()
print('--- 物理导出量: 与特征的相关 / CV ---')
import lightgbm as lgb
from sklearn.model_selection import KFold
def cv(yv,name):
    kf=list(KFold(4,shuffle=True,random_state=0).split(X)); oof=np.zeros(n); nv=np.zeros(n)
    for a,b in kf:
        nv[b]=np.median(yv[a])
        m=lgb.LGBMRegressor(objective='mae',n_estimators=150,learning_rate=0.06,num_leaves=15,n_jobs=2,verbose=-1,random_state=0).fit(X[a],yv[a]); oof[b]=m.predict(X[b])
    print('   %-26s 常数 %.5f -> GBM %.5f   dScore=%+.4f'%(name,wm(yv,nv),wm(yv,oof),100*0.5*(wm(yv,nv)-wm(yv,oof))))
cv(YI,'tap_iron'); cv(YT,'tap_time_len'); cv(YI/YT,'rate iron/time')
cv(np.log(YI)-np.log(YT),'log(iron)-log(time)'); cv(YI*YT,'iron x time')
print()
print('--- CCA (线性多变量) + 置换 ---')
def std(v): return (v-v.mean())/v.std()
Z=np.c_[std(YI),std(YT)]
def cca2(X,Z):
    Xc=X-X.mean(0); Zc=Z-Z.mean(0)
    Qx,_=np.linalg.qr(Xc); Qz,_=np.linalg.qr(Zc); s2=np.linalg.svd(Qx.T@Qz,compute_uv=False)
    return s2[0]**2+s2[1]**2
obs=cca2(X,Z); r=np.random.RandomState(1); nl=[cca2(X,Z[r.permutation(n)]) for _ in range(300)]; nl=np.array(nl)
print('   R2sum=%.5f 零分布 %.5f+-%.5f p=%.4f'%(obs,nl.mean(),nl.std(),(1+(nl>=obs).sum())/(1+len(nl))))
print()
print('--- HSIC (任意依赖) + 置换, 子样本 n=1500 ---')
ix=rng.choice(n,1500,replace=False); Xs=X[ix]; YIs=YI[ix]; YTs=YT[ix]; ns=len(ix)
H=np.eye(ns)-np.ones((ns,ns))/ns
def med(A):
    D=pairwise_distances(A); m=np.median(D[D>0]); return 1.0/(m*m+1e-12)
Kx=H@rbf_kernel(Xs,gamma=med(Xs))@H
def hsic_test(Yv,label,nperm=200,seed=5):
    r=np.random.RandomState(seed); Yv=np.asarray(Yv).reshape(ns,-1)
    Ysv=StandardScaler().fit_transform(Yv); g=med(Ysv)
    Ky=H@rbf_kernel(Ysv,gamma=g)@H; o=np.sum(Kx*Ky)/ns**2
    null=[np.sum(Kx*Ky[np.ix_(p,p)])/ns**2 for p in (r.permutation(ns) for _ in range(nperm))]
    null=np.array(null)
    print('   %-24s HSIC=%.6f 零分布 %.6f+-%.6f p=%.4f'%(label,o,null.mean(),null.std(),(1+(null>=o).sum())/(1+len(null))))
hsic_test(np.c_[YIs,YTs],'Y=(iron,time)'); hsic_test(YIs,'Y=iron'); hsic_test(YTs,'Y=time'); hsic_test(YIs/YTs,'Y=rate')
