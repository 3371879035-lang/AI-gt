# -*- coding: utf-8 -*-
"""近邻外推法估计噪声底 -> 推算本赛题理论极限"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); yI=d.tap_iron.values; yT=d.tap_time_len.values; n=len(X)
Xs=StandardScaler().fit_transform(X)
nn=NearestNeighbors(n_neighbors=26).fit(Xs); dist,idx=nn.kneighbors(Xs)
print('='*84); print('噪声底估计: 近邻标签平方差 随 距离 的变化, 外推 d->0')
print('='*84)
res={}
for nm,y in [('iron',yI),('time',yT)]:
    D=[];M=[]
    for k in range(1,26):
        D.append(dist[:,k].mean()); M.append(((y-y[idx[:,k]])**2).mean())
    D=np.array(D); M=np.array(M)
    print('  %s: 最近邻(k=1) 距离 %.2f 平方差 %.1f | k=25 距离 %.2f 平方差 %.1f'%(nm,D[0],M[0],D[-1],M[-1]))
    # 线性外推到 d=0, 以及用 d^2 外推
    for deg,lab in [(1,'按d线性'),(2,'按d^2')]:
        cf=np.polyfit(D**deg,M,1); a=np.polyval(cf,0)
        print('     外推(%-6s): d->0 处 平方差 = %.1f  -> 噪声 std = %.2f'%(lab,a,np.sqrt(max(a,0)/2)))
    cf=np.polyfit(D,M,1); sigma=np.sqrt(max(np.polyval(cf,0),0)/2)
    res[nm]=sigma
    print('     => 采用线性外推: sigma_%s = %.2f (标签std %.2f, 可解释方差上限 R2=%.4f)'%(nm,sigma,y.std(),1-(sigma**2)/(y.std()**2)))
print()
print('='*84); print('由此推算的理论极限')
print('='*84)
sI,sT=res['iron'],res['time']
# 高斯噪声下 E|e| = sigma*sqrt(2/pi)
for nm,s,mu in [('iron',sI,yI.mean()),('time',sT,yT.mean())]:
    print('  %-5s 噪声std=%.2f  理论最优MAE=%.2f  归一化=%.5f'%(nm,s,s*np.sqrt(2/np.pi),s*np.sqrt(2/np.pi)/mu))
mi=sI*np.sqrt(2/np.pi)/yI.mean(); mt=sT*np.sqrt(2/np.pi)/yT.mean()
print('  => 理论最高分 ≈ 100 - 50*(%.5f + %.5f) = %.2f'%(mi,mt,100-50*(mi+mt)))
print()
print('  对照: 我们的24模型堆叠 OOF iron 0.03906 / time 0.04067 -> 96.013')
print('        排行榜榜首 96.3610')
