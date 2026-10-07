# -*- coding: utf-8 -*-
"""V21 = V20Y + V16A式 air_speed 特征增量 (把已验证的IMQ特征增量嫁接到V20Y铁量上)"""
import sys, numpy as np, pandas as pd, hashlib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
R=r'D:\AI+钢铁\work\gpt_repo'
UC=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio','spout_no']
class IMQPairBasis:
    def __init__(self,cols,gamma=.5,centers=13,alpha=.3):
        self.cols=list(cols); self.gamma=gamma; self.centers=centers; self.alpha=alpha
    def _k(self,x,c):
        d=x[:,None]-c[None,:]; return 1/np.sqrt(1+self.gamma*d*d)
    def fit(self,D,y):
        X=D[self.cols].to_numpy(float); self.sc=StandardScaler().fit(X); X=self.sc.transform(X)
        qs=np.linspace(.05,.95,self.centers); self.cs=[]; blocks=[]
        for j in range(X.shape[1]):
            c=np.quantile(X[:,j],qs); self.cs.append(c); blocks.append(self._k(X[:,j],c))
        a=self.cols.index('fuel_rate'); b=self.cols.index('all_quality')
        P=list(blocks); P.append((blocks[a][:,:,None]*blocks[b][:,None,:]).reshape(len(X),-1))
        self.model=Ridge(alpha=self.alpha).fit(np.concatenate(P,1),np.asarray(y,float)); return self
    def predict(self,D):
        X=self.sc.transform(D[self.cols].to_numpy(float))
        blocks=[self._k(X[:,j],self.cs[j]) for j in range(X.shape[1])]
        a=self.cols.index('fuel_rate'); b=self.cols.index('all_quality')
        P=list(blocks); P.append((blocks[a][:,:,None]*blocks[b][:,None,:]).reshape(len(X),-1))
        return self.model.predict(np.concatenate(P,1))
DD=Path(R)/'work'/'round2_v2_20260922_96.2534'/'data'
tr=pd.read_csv(DD/'train_samples.csv').merge(pd.read_csv(DD/'train_features.csv'),on='sample_id')
ts=pd.read_csv(DD/'test_samples.csv'); te=ts.merge(pd.read_csv(DD/'test_features.csv'),on='sample_id')
V20Y=pd.read_csv(Path(R)/'work'/'v20y_final_20260926'/'submission'/'result.csv')
assert ts.sample_id.astype(str).tolist()==V20Y.sample_id.astype(str).tolist()
y=np.c_[np.log(tr.tap_iron.to_numpy(float)),np.log(tr.tap_time_len.to_numpy(float))]
base=IMQPairBasis(UC).fit(tr,y); air=IMQPairBasis(UC+['air_speed']).fit(tr,y)
qb=base.predict(te); qa=air.predict(te)
t=V20Y.pred_tap_time_len.to_numpy(float)                 # ★ 用V20Y(即V18E)的时长做反解
rb=np.exp(qb[:,0]-.35*qb[:,1]+.35*np.log(t)); ra=np.exp(qa[:,0]-.35*qa[:,1]+.35*np.log(t))
d_air=0.5*(ra-rb)
iron=V20Y.pred_tap_iron.to_numpy(float)+d_air
print('air_speed增量: 均值 %+.3f 吨 | 平均|Δ| %.3f | 最大|Δ| %.3f'%(d_air.mean(),np.abs(d_air).mean(),np.abs(d_air).max()))
out=pd.DataFrame({'sample_id':ts.sample_id.astype(str),'pred_tap_iron':iron,'pred_tap_time_len':t})
assert len(out)==322 and out.sample_id.is_unique and np.isfinite(out.iloc[:,1:].to_numpy()).all() and (out.iloc[:,1:]>0).all().all()
csv=r'D:\AI+钢铁\work\v21_air_delta_result.csv'; out.to_csv(csv,index=False,float_format='%.10f')
import zipfile,os
zp=r'D:\AI+钢铁\submit_v21_v20y_airdelta.zip'
if os.path.exists(zp): os.remove(zp)
with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z: z.write(csv,'result.csv')
print('已生成:',zp,os.path.getsize(zp),'bytes')
print('CSV sha256:',hashlib.sha256(open(csv,'rb').read()).hexdigest())
print('ZIP sha256:',hashlib.sha256(open(zp,'rb').read()).hexdigest())
print('V20Y(基准) CSV sha256: d6264a891299a8f846cd6e58e026b5ad44fa735f28d27b24391dcaafc25d8852')
print(out.describe().T.round(2).to_string())
