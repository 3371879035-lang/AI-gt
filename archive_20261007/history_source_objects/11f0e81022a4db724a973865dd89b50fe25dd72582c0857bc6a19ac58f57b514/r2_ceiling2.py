# -*- coding: utf-8 -*-
"""严格分数上限曲线: 用经验分布的 copula 构造"已知 ρ 强度信息"时的最优(条件中位数)预测"""
import numpy as np, pandas as pd
from scipy.stats import norm
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv')
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def ceiling_curve(y, rhos, n_rep=6):
    y=np.sort(y); n=len(y); ys=np.sort(y)
    def Finv(u): return ys[np.clip((u*n).astype(int),0,n-1)]
    def F(x): return np.searchsorted(ys,x,side='right')/n
    res=[]
    for rho in rhos:
        W=[];R2=[];S=[]
        for _ in range(n_rep):
            z=norm.rvs(size=n); w=norm.rvs(size=n)
            v=rho*z+np.sqrt(max(0,1-rho**2))*w
            ysim=Finv(norm.cdf(v))                 # 与 z 相关的标签
            p=Finv(norm.cdf(rho*z))                # 给定 z 的条件中位数 = MAE 最优预测
            W.append(wm(ysim,p)); R2.append(1-((ysim-p)**2).sum()/((ysim-ysim.mean())**2).sum())
        res.append((rho,np.mean(W),np.mean(R2)))
    return res
rhos=np.array([0,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
print('='*84); print('复赛标签分布下的理论分数上限 (copula: ρ=信息强度, R2=预测-标签决定系数)')
print('='*84)
print('   ρ   |  R2(实数) | WMAPE_iron | WMAPE_time | 最高分 | 综合评价')
for rho,wi,_ in ceiling_curve(d.tap_iron.values,rhos):
    tmp=ceiling_curve(d.tap_time_len.values,[rho],n_rep=6)[0]
    wt=tmp[1]
    r2=np.mean([_]*1) if False else None
    # 重新算两目标的平均 R2
    r2i=ceiling_curve(d.tap_iron.values,[rho],n_rep=6)[0][2]; r2t=tmp[2]
    s=100*(1-0.5*wi-0.5*wt)
    note=''
    if abs(rho-0)<1e-9: note='<== 无信息硬上限 (就是常数中位数)'
    if abs(rho-0.638)<1e-9: note=''
    print('  %.2f |   %.3f   |   %.4f   |   %.4f   | %5.2f  | %s'%(rho,(r2i+r2t)/2,wi,wt,s,note))
print()
print('='*84); print('反推: 目标分数 -> 需要的 R2 与信息强度 ρ')
print('='*84)
cache={}
fine=np.arange(0,1.001,0.02)
for rho in fine:
    a=ceiling_curve(d.tap_iron.values,[rho],n_rep=8)[0]; b=ceiling_curve(d.tap_time_len.values,[rho],n_rep=8)[0]
    s=100*(1-0.5*a[1]-0.5*b[1]); cache[rho]=(s,(a[2]+b[2])/2)
rows=sorted(cache.items(),key=lambda kv:kv[1][0])
for T in [84.5,85,86,87,88,90,95]:
    rho,(s,r2)=min(rows,key=lambda kv:abs(kv[1][0]-T))
    print('  %5.1f 分 -> 需要 ρ≈%.2f,  R2≈%.2f'%(T,rho,r2))
print()
print('='*84); print('对照: 本赛题实际能达到的信息强度上限')
print('='*84)
print('  21 个特征与标签的最大 |相关系数| = 0.028 (n=2754, 抽样标准误 0.019) -> 单变量 R2 ≈ 0.0008')
print('  Ridge 5折CV R2 = -0.0043 / -0.0041 (置换零分布 -0.0037±0.0021)')
print('  校准功效: 真实线性 R2=1% 有 7/10 概率被检出, R2=2% 为 10/10 -> 真实 R2 上限约 1%')
print('  => 对应 ρ ≈ sqrt(0.01) ≈ 0.10,  按上表得分上限 ≈ 85.1 的绝对乐观情形下也仅比常数高 ~0.5 分')
