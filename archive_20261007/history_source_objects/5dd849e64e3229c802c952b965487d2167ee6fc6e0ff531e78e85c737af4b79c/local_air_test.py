# -*- coding: utf-8 -*-
"""纯本地配对验证: IMQ[UC] vs IMQ[UC+air_speed], 同折同一时长反解"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
R=r'D:\AI+钢铁\work\gpt_repo'
UC=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio','spout_no']
class IMQ:
    def __init__(self,cols,gamma=.5,centers=13,alpha=.3):
        self.cols=list(cols); self.gamma=gamma; self.centers=centers; self.alpha=alpha
    def _k(self,x,c):
        d=x[:,None]-c[None,:]; return 1/np.sqrt(1+self.gamma*d*d)
    def fit(self,D,y):
        X=D[self.cols].to_numpy(float); self.sc=StandardScaler().fit(X); X=self.sc.transform(X)
        qs=np.linspace(.05,.95,self.centers); self.cs=[]; B=[]
        for j in range(X.shape[1]):
            c=np.quantile(X[:,j],qs); self.cs.append(c); B.append(self._k(X[:,j],c))
        a=self.cols.index('fuel_rate'); b=self.cols.index('all_quality')
        P=list(B); P.append((B[a][:,:,None]*B[b][:,None,:]).reshape(len(X),-1))
        self.m=Ridge(alpha=self.alpha).fit(np.concatenate(P,1),np.asarray(y,float)); return self
    def predict(self,D):
        X=self.sc.transform(D[self.cols].to_numpy(float))
        B=[self._k(X[:,j],self.cs[j]) for j in range(X.shape[1])]
        a=self.cols.index('fuel_rate'); b=self.cols.index('all_quality')
        P=list(B); P.append((B[a][:,:,None]*B[b][:,None,:]).reshape(len(X),-1))
        return self.m.predict(np.concatenate(P,1))
DD='D:/AI+钢铁/work/gpt_repo/work/round2_v2_20260922_96.2534/data'
tr=pd.read_csv(DD+'/train_samples.csv').merge(pd.read_csv(DD+'/train_features.csv'),on='sample_id')
y=np.c_[np.log(tr.tap_iron.to_numpy(float)),np.log(tr.tap_time_len.to_numpy(float))]
n=len(tr); cache=np.load(r'D:\AI+钢铁\work\anchor_cache.npz')
def wm1(a,b): return np.abs(a-b).sum()/np.abs(a).sum()
t0=time.time()
print('=== 本地配对: 同一折、同一时长反解, 只改 IMQ 特征集 ===')
for seed in (0,99):
    g=[]; wb=[]; wa=[]
    for k in range(5):
        tri=cache['s%d_f%d_tr'%(seed,k)]; vai=cache['s%d_f%d_va'%(seed,k)]
        Dtr=tr.iloc[tri].reset_index(drop=True)
        mB=IMQ(UC).fit(Dtr,y[tri]); qB=mB.predict(tr.iloc[vai])
        mA=IMQ(UC+['air_speed']).fit(Dtr,y[tri]); qA=mA.predict(tr.iloc[vai])
        t=np.exp(y[vai,1])                      # 用同一真实时长反解(隔离特征影响)
        rB=np.exp(qB[:,0]-.35*qB[:,1]+.35*np.log(t))
        rA=np.exp(qA[:,0]-.35*qA[:,1]+.35*np.log(t))
        sb=wm1(np.exp(y[vai,0]),rB); sa=wm1(np.exp(y[vai,0]),rA)
        wb.append(sb); wa.append(sa); g.append((sb-sa)*100/2)   # iron占0.5权重
    print('  seed%d: UC 铁量WMAPE %.5f | +air_speed %.5f | 逐折增益(分) %s | 均值 %+.4f | 正向 %d/5'%(
        seed,np.mean(wb),np.mean(wa),['%+.4f'%x for x in g],np.mean(g),sum(1 for x in g if x>0)),flush=True)
print('用时 %.0fs'%(time.time()-t0))
