# -*- coding: utf-8 -*-
"""后处理: 尺度展开 / 分位数映射 / 中位数校准 (在L1堆叠OOF上验证)"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from sklearn.isotonic import IsotonicRegression
W=r'D:\AI+钢铁\work'
z=np.load(W+r'\v2_l1w.npz',allow_pickle=True)  # 仅权重, 需要OOF
zb=np.load(W+r'\v2_bag_src.npz',allow_pickle=True)
PI=zb['PI']; PT=zb['PT']; yI=zb['yI']; yT=zb['yT']; n=len(yI)
wI,bI=z['wI'],z['bI']; wT,bT=z['wT'],z['bT']
pI=PI.T@wI+bI; pT=PT.T@wT+bT
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
print('原始 OOF: iron %.5f  time %.5f  -> %.3f 分'%(wm(yI,pI),wm(yT,pT),100-50*(wm(yI,pI)+wm(yT,pT))))
print()
print('--- 1) 尺度展开 p = m + a*(p-m) ---')
for nm,y,p in [('iron',yI,pI),('time',yT,pT)]:
    m=y.mean(); best=None
    for a in np.arange(0.9,1.41,0.02):
        v=wm(y,m+a*(p-m))
        if best is None or v<best[0]: best=(v,a)
    print('   %-5s a=%.2f -> %.5f (原始 %.5f, 改善 %.5f)'%(nm,best[1],best[0],wm(y,p),wm(y,p)-best[0]))
print()
print('--- 2) 分位数映射 (等频映射到训练标签分布), 5折验证 ---')
for nm,y,p in [('iron',yI,pI),('time',yT,pT)]:
    oof=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(y):
        # 用训练折的预测-标签分布做映射
        q=np.linspace(0,1,201)
        pq=np.quantile(p[tr],q); yq=np.quantile(y[tr],q)
        oof[va]=np.interp(p[va],pq,yq)
    print('   %-5s 分位映射 %.5f (原始 %.5f, 改善 %+.5f)'%(nm,wm(y,oof),wm(y,p),wm(y,p)-wm(y,oof)))
print()
print('--- 3) 组合: 先分位映射再尺度展开(交叉验证) ---')
tot=0
for nm,y,p in [('iron',yI,pI),('time',yT,pT)]:
    oof=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(y):
        q=np.linspace(0,1,201); pq=np.quantile(p[tr],q); yq=np.quantile(y[tr],q)
        pv=np.interp(p[va],pq,yq)
        m=y[tr].mean(); best=None
        for a in np.arange(0.9,1.41,0.02):
            v=wm(y[tr],m+a*(np.interp(p[tr],pq,yq)-m))
            if best is None or v<best[0]: best=(v,a)
        oof[va]=m+best[1]*(pv-m)
    print('   %-5s %.5f (原始 %.5f, 改善 %+.5f)  a=%.2f'%(nm,wm(y,oof),wm(y,p),wm(y,p)-wm(y,oof),best[1]))
    tot+=wm(y,oof)
print('   组合分 %.3f'%(100-50*tot))
