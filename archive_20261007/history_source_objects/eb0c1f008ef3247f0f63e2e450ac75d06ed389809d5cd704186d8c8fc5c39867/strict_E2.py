# -*- coding: utf-8 -*-
"""严格版 E2: train/test 高阶结构差异的来源(是否"扰动/重采样"型差异)"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy import stats
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv').merge(pd.read_csv(R+r'\复赛_train\train_features.csv'),on='sample_id')
e=pd.read_csv(R+r'\复赛_test\test_samples.csv').merge(pd.read_csv(R+r'\复赛_test\test_features.csv'),on='sample_id')
C=[c for c in e.columns if c not in ('sample_id','spout_no')]
A=d[C].values.astype(float); B=e[C].values.astype(float)
sc=StandardScaler().fit(A); As, Bs = sc.transform(A), sc.transform(B)
print('='*88); print('1) 局部密度/最近邻结构: 测试集像是从训练集"扰动/重采样"出来的吗?')
print('='*88)
nnA=NearestNeighbors(n_neighbors=2).fit(As); dAA,_=nnA.kneighbors(As)
nnB=NearestNeighbors(n_neighbors=1).fit(As); dBA,_=nnB.kneighbors(Bs)
nnAB=NearestNeighbors(n_neighbors=1).fit(Bs); dAB,_=nnAB.kneighbors(As)
print('  训练->训练(排除自身) NN距离: 中位 %.4f  1%%分位 %.4f  5%%分位 %.4f'%(np.median(dAA[:,1]),np.percentile(dAA[:,1],1),np.percentile(dAA[:,1],5)))
print('  测试->训练           NN距离: 中位 %.4f  1%%分位 %.4f  5%%分位 %.4f'%(np.median(dBA[:,0]),np.percentile(dBA[:,0],1),np.percentile(dBA[:,0],5)))
print('  训练->测试           NN距离: 中位 %.4f'%np.median(dAB[:,0]))
# 置换零分布
rng=np.random.RandomState(0); pooled=np.vstack([As,Bs]); stat=[]
for _ in range(30):
    p=rng.permutation(len(pooled)); g1=pooled[p[:len(As)]]; g2=pooled[p[len(As):]]
    m=NearestNeighbors(n_neighbors=2).fit(g1); dd,_=m.kneighbors(g1)
    m2=NearestNeighbors(n_neighbors=1).fit(g1); d2,_=m2.kneighbors(g2)
    stat.append((np.median(dd[:,1]),np.median(d2[:,0])))
stat=np.array(stat)
print('  置换零分布(随机切分的话应当如此): 组内NN中位 %.4f   跨组NN中位 %.4f'%(stat[:,0].mean(),stat[:,1].mean()))
print('  => 实测 测试->训练(%.4f) 相比零分布(%.4f) %s'%(np.median(dBA[:,0]),stat[:,1].mean(),'更近(存在重采样/扰动痕迹)' if np.median(dBA[:,0])<stat[:,1].mean()-3*stat[:,1].std() else '无异常'))
print()
print('='*88); print('2) 各特征高阶矩差异 (方差/偏度/峰度, 训练 vs 测试)')
print('='*88)
rows=[]
for i,c in enumerate(C):
    a,b=As[:,i],Bs[:,i]
    rows.append((c,a.std(),b.std(),stats.skew(a),stats.skew(b),stats.kurtosis(a),stats.kurtosis(b)))
r=pd.DataFrame(rows,columns=['feat','sd_tr','sd_te','skew_tr','skew_te','kurt_tr','kurt_te'])
r['d_sd']=r.sd_te-r.sd_tr; r['d_kurt']=r.kurt_te-r.kurt_tr
print(r.round(3).sort_values('d_sd',key=abs,ascending=False).to_string(index=False))
print()
print('  |Δsd| 中位 %.3f ; |Δ峰度| 中位 %.3f -> %s'%(r.d_sd.abs().median(),r.d_kurt.abs().median(),
      '测试集整体更"平滑/收缩"(方差变小), 与"在训练点附近扰动重采样"一致' if r.d_sd.mean()<0 else '测试集方差不比训练小'))
print()
print('='*88); print('3) 相关结构差异')
print('='*88)
Ca=pd.DataFrame(As,columns=C).corr().values; Cb=pd.DataFrame(Bs,columns=C).corr().values
iu=np.triu_indices_from(Ca,1)
print('  两集合相关矩阵元素相关 = %.4f ; |Δcorr| 中位 %.4f 最大 %.4f'%(np.corrcoef(Ca[iu],Cb[iu])[0,1],np.abs(Ca[iu]-Cb[iu]).mean(),np.abs(Ca[iu]-Cb[iu]).max()))
print()
print('='*88); print('4) 关键判断: 这些差异是否可能带来标签可预测性?')
print('='*88)
print('  - 高阶结构差异(方差收缩/局部密度)能解释非线性对抗AUC≈0.8, 但它只涉及 X 的分布,')
print('    并不提供任何关于 Y 的信息; 训练集上 Y 与 X 的独立关系仍未被打破。')
print('  - 然而, 若官方是"在旧样本上扰动生成新样本"(features 与 labels 一起搬移), 那么测试标签')
print('    会与测试特征重新相关 -> 而训练集上就会看到这种相关性。实测训练集上无任何信号,')
print('    因此该情形被训练集自身的数据证伪(除非 train/test 用不同生成规则, 不可识别)。')
