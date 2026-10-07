# -*- coding: utf-8 -*-
"""分数上限曲线: 模型能解释的方差比例 R2  ->  理论上能达到的最高分"""
import numpy as np, pandas as pd
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv')
yi=d.tap_iron.values; yt=d.tap_time_len.values
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
rng=np.random.RandomState(0)
def score_for_R2(y, r2, n_sim=200):
    """构造"已知 y 的 r2 比例信息"时的最优预测, 计算 WMAPE 与 Score"""
    mu,sd=y.mean(),y.std(); rho=np.sqrt(r2)
    out=[]
    for _ in range(n_sim):
        z=(y-mu)/sd
        e=rng.normal(size=len(y))
        p=mu+sd*(rho*z+np.sqrt(max(0,1-r2))*e)   # 最优条件均值预测
        out.append(wm(y,p))
    return np.mean(out)
print('='*72)
print('分数上限曲线 (基于复赛训练集标签分布, 322 条样本的期望)')
print('='*72)
print('  可解释方差R2 | WMAPE_iron | WMAPE_time |  最高分  | 说明')
base=sorted([0,0.001,0.005,0.01,0.02,0.05,0.1,0.2,0.3,0.5,0.7,1.0])
for r2 in base:
    wi=score_for_R2(yi,r2); wt=score_for_R2(yt,r2); s=100*(1-0.5*wi-0.5*wt)
    tag=''
    if r2==0: tag='<-- 与特征无关时的硬上限(常数=中位数)'
    if r2==0.01: tag='<-- 本赛题实测 R2 上限'
    if r2==0.1: tag=''
    if abs(s-90)<3: tag+=' <-- 90分档需要 R2 约 %.2f'%r2
    print('   %6.3f     |   %.4f   |   %.4f   |  %5.2f   | %s'%(r2,wi,wt,s,tag))
print()
print('='*72)
print('反推: 要达到指定分数, 需要解释多少标签方差(R2)?')
print('='*72)
targets=[84.6,85,86,87,88,89,90,92,95]
rows=[]
for r2 in np.arange(0.0,1.001,0.01):
    wi=score_for_R2(yi,r2,60); wt=score_for_R2(yt,r2,60); s=100*(1-0.5*wi-0.5*wt)
    rows.append((s,r2,wi,wt))
rows.sort()
for T in targets:
    best=min(rows,key=lambda z:abs(z[0]-T))
    print('  %5.1f 分  ->  需要 R2 ≈ %.2f  (WMAPE_iron %.4f / WMAPE_time %.4f)'%(T,best[1],best[2],best[3]))
print()
print('基准线对照: 有效成绩阈值 80 分 -> 需要 R2 ≈ %.2f (即"什么都不做"即可超过)'%min(rows,key=lambda z:abs(z[0]-80))[1])
print()
print('='*72)
print('主观水位: 常数预测在不同评价集上的实际分数(自助抽样)')
print('='*72)
ci,ct=np.median(yi),np.median(yt)
sc=[];sco=[]
for _ in range(3000):
    idx=rng.randint(0,len(d),322)
    a,b=yi[idx],yt[idx]
    sc.append(100*(1-0.5*wm(a,ci)-0.5*wm(b,ct)))
    sco.append(100*(1-0.5*wm(a,np.median(a))-0.5*wm(b,np.median(b))))  # 若已知评价集真实中位数的"上帝版"
sc=np.array(sc);sco=np.array(sco)
print('  用训练集中位数(现实): 期望 %.2f, 90%%区间 [%.2f, %.2f]'%(sc.mean(),np.percentile(sc,5),np.percentile(sc,95)))
print('  用评价集真实中位数(上帝): 期望 %.2f'%sco.mean())
print('  => 常数预测即便有上帝视角, 也只能再多 %.2f 分'%(sco.mean()-sc.mean()))
