# -*- coding: utf-8 -*-
"""严格版 A: 问题定义 + Null ceiling S0 的精确计算与有限样本分布 + 无分布假设的分数需求表"""
import numpy as np, pandas as pd
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv')
YI=d.tap_iron.values.astype(float); YT=d.tap_time_len.values.astype(float)
n=len(d)
print('='*80); print('STEP 1-2: 最佳常数基线 S0 的严格计算(不做任何分布假设)')
print('='*80)
cI=np.median(YI); cT=np.median(YT)
rI=np.abs(YI-cI).sum()/YI.sum(); rT=np.abs(YT-cT).sum()/YT.sum()
S0=100*(1-0.5*rI-0.5*rT)
print('  训练集最优常数(样本中位数): cI=%.6f  cT=%.6f'%(cI,cT))
print('  归一化绝对偏差: rI=%.6f  rT=%.6f'%(rI,rT))
print('  S0(train) = 100*(1-0.5*rI-0.5*rT) = %.6f   <-- 这是训练分布上的最佳常数分数'%S0)
print('  绝对偏差(吨/分钟): MAE_iron=%.4f  MAE_time=%.4f'%(np.abs(YI-cI).mean(),np.abs(YT-cT).mean()))
print()
print('='*80); print('STEP 2b: 322 条隐藏测试集的有限样本波动 (bootstrap, 用本提交的固定常数)')
print('='*80)
rng=np.random.RandomState(7); B=20000
idx=rng.randint(0,n,size=(B,322))
yI=YI[idx]; yT=YT[idx]
s_fix=100*(1-0.5*np.abs(yI-cI).sum(1)/yI.sum(1)-0.5*np.abs(yT-cT).sum(1)/yT.sum(1))
mI=np.median(yI,axis=1); mT=np.median(yT,axis=1)
s_orc=100*(1-0.5*np.abs(yI-mI[:,None]).sum(1)/yI.sum(1)-0.5*np.abs(yT-mT[:,None]).sum(1)/yT.sum(1))
print('  A. 固定常数(本提交)在 322 条测试集上的分数: 期望 %.4f, 标准差 %.4f'%(s_fix.mean(),s_fix.std()))
print('     2.5%%~97.5%% 预测区间: [%.3f, %.3f]   5%%~95%%: [%.3f, %.3f]'%(np.percentile(s_fix,2.5),np.percentile(s_fix,97.5),np.percentile(s_fix,5),np.percentile(s_fix,95)))
print('     P(S>=80)=%.4f  P(S>=84)=%.4f  P(S>=85)=%.4f'%((s_fix>=80).mean(),(s_fix>=84).mean(),(s_fix>=85).mean()))
print('  B. 上帝版常数(知道测试集自己的中位数)分数: 期望 %.4f, 标准差 %.4f'%(s_orc.mean(),s_orc.std()))
print('     中位数估计误差造成的期望损失 = %.4f 分  (95%%分位 %.4f)'%(s_orc.mean()-s_fix.mean(),np.percentile(s_orc-s_fix,95)))
print('  注: 若 Y 与 X 独立且 P_test(Y)=P_train(Y), 则任何模型的期望分 <= B 的期望 %.4f'%s_orc.mean())
print()
print('='*80); print('STEP 3: 分数需求表 -- 直接用绝对偏差表示, 不经过 R2/CV/正态近似')
print('='*80)
print('  Score = 100 - 50*(rI + rT), 其中 r=MAE/mean(Y) 为归一化绝对偏差')
print('  当前 null: rI=%.5f, rT=%.5f, 平均 %.5f  ->  %.2f 分'%(rI,rT,(rI+rT)/2,S0))
print()
print('  目标分 | 需要 (rI+rT)/2 | 需要各目标降幅 | MAE_iron 需<= | MAE_time 需<= | 说明')
for T in [85,86,87,88,90,92]:
    need=(1-T/100)*2/2*2  # 0.5*(rI+rT) = 1-T/100
    need_avg=(1-T/100)    # need_avg = 0.5*(rI+rT)
    cur_avg=(rI+rT)/2
    ratio=(need_avg/cur_avg)
    print('   %4d  |     %.5f      |    -%.1f%%      |    %6.2f 吨   |    %6.2f 分   | %s'%(
        T,need_avg,(1-ratio)*100,np.abs(YI-cI).mean()*ratio,np.abs(YT-cT).mean()*ratio,
        '需把绝对误差整体压缩到当前的 %.1f%%'%(ratio*100)))
print()
print('  (上表是恒等换算: 只要 MAE 降不到该水平, 分数就上不去; 与用什么模型无关)')
print()
print('='*80); print('STEP 7a: 标签分布偏移敏感性 (常数预测, 训练常数固定不变)')
print('='*80)
print('  情形                       | 用训练常数的分数 | 用(上帝)最优常数 | 后悔值')
for name,f in [('原样',lambda y:y),
               ('整体缩放 +5%',lambda y:y*1.05),
               ('整体缩放 -5%',lambda y:y*0.95),
               ('整体缩放 +10%',lambda y:y*1.10),
               ('整体平移 +0.3 sd',lambda y:y+0.3*YI.std()),
               ('整体平移 -0.3 sd',lambda y:y-0.3*YI.std())]:
    yy=f(YI); tt=f(YT)
    s_fix=100*(1-0.5*np.abs(yy-cI).sum()/yy.sum()-0.5*np.abs(tt-cT).sum()/tt.sum())
    s_best=100*(1-0.5*np.abs(yy-np.median(yy)).sum()/yy.sum()-0.5*np.abs(tt-np.median(tt)).sum()/tt.sum())
    print('  %-24s |     %7.3f      |     %7.3f      |  %.3f'%(name,s_fix,s_best,s_best-s_fix))
print()
print('  注意: WMAPE 对整体缩放近似不敏感(分子分母同尺度), 对整体平移才敏感。')
