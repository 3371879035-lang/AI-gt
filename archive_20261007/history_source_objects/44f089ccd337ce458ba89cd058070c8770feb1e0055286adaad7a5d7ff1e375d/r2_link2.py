import pandas as pd, numpy as np, sys
sys.path.insert(0,r'D:\AI+钢铁\work')
from baseline_v1 import load, OPC, BCC
from ablation import build_feats
pd.set_option('display.width',250)
R=r'D:\AI+钢铁\复赛数据'
tr2=pd.read_csv(R+r'\复赛_train\train_samples.csv'); tf2=pd.read_csv(R+r'\复赛_train\train_features.csv')
te2=pd.read_csv(R+r'\复赛_test\test_samples.csv');  ef2=pd.read_csv(R+r'\复赛_test\test_features.csv')
d2=tr2.merge(tf2,on='sample_id'); e2=te2.merge(ef2,on='sample_id')
otr,ta,tb,tc,op,bc,hi=load()
otr=otr.sort_values('reference_time').reset_index(drop=True)
X1=build_feats(otr,otr,op,bc,['op','bc']); X1.columns=[c.replace('op1_','').replace('bcL_','') for c in X1.columns]
print('=== A) 特征间相关结构是否保留(初赛快照 vs 复赛) ===')
pairs=[('air_volume','cold_air_press'),('upper_press_diff','total_press_diff'),('lower_press_diff','total_press_diff'),
       ('upper_press_diff','lower_press_diff'),('air_volume','air_speed'),('fuel_rate','coke_rate'),
       ('all_quality','coke_rate'),('pig','all_quality'),('coal_rate','oxygen'),('hot_air_temp','gas_rate'),
       ('furnace_top_temp_avg','furnace_throat_temp'),('cold_air_press','hot_air_press')]
A=X1[OPC+BCC].corr(); B=d2[OPC+BCC].corr()
for a,b in pairs:
    print('  %-20s %-20s 初赛 %+.3f   复赛 %+.3f'%(a,b,A.loc[a,b],B.loc[a,b]))
print('  全矩阵 |corr| 均值: 初赛 %.3f  复赛 %.3f'%(A.values[np.triu_indices_from(A,1)].__abs__().mean(), B.values[np.triu_indices_from(B,1)].__abs__().mean()))
print()
print('=== B) 各特征在文件顺序上的自相关(是否存在隐藏排序) ===')
for nm,dd in [('复赛train',d2),('复赛test',e2)]:
    ac=[pd.Series(dd[c].values).autocorr(1) for c in OPC+BCC]
    print('  %-9s 特征 lag1 自相关: 中位 %.3f 最大 %.3f (%s)'%(nm,np.median(ac),np.max(np.abs(ac)),(OPC+BCC)[int(np.argmax(np.abs(ac)))]))
print()
print('=== C) 训练/测试特征分布是否一致 (KS 检验 p 值) ===')
from scipy.stats import ks_2samp
bad=[]
for c in OPC+BCC:
    s=ks_2samp(d2[c],e2[c]); 
    if s.pvalue<0.01: bad.append((c,round(s.pvalue,5),round(d2[c].mean(),3),round(e2[c].mean(),3)))
print('  KS p<0.01 的特征:', bad if bad else '无')
print()
print('=== D) 训练特征 1-近邻(同集合内) 距离分布 & 标签差异 ===')
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
Z=StandardScaler().fit_transform(d2[OPC+BCC].values)
dist,idx=NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)
print('  样本-最近邻距离: 中位 %.3f  1%%分位 %.3f'%(np.median(dist[:,1]),np.percentile(dist[:,1],1)))
dif=np.abs(d2.tap_iron.values-d2.tap_iron.values[idx[:,1]])
print('  最近邻的标签差 |Δiron| 中位 %.1f (标签自身标准差 %.1f)'%(np.median(dif),d2.tap_iron.std()))
print()
print('=== E) sample_id 哈希是否携带信息(各种派生量相关) ===')
h=d2.sample_id.str.replace('R2S_TRAIN_','',regex=False)
for nm,v in [('int值',h.apply(lambda s:int(s,16))),
             ('数字和',h.apply(lambda s:sum(int(ch,16) for ch in s))),
             ('前4位',h.str[:4].apply(lambda s:int(s,16))),
             ('后4位',h.str[-4:].apply(lambda s:int(s,16)))]:
    print('  %-6s 与 iron 相关 %+.4f  与 time 相关 %+.4f'%(nm,np.corrcoef(v,d2.tap_iron)[0,1],np.corrcoef(v,d2.tap_time_len)[0,1]))
print()
print('=== F) spout_no 分组 ===')
print(d2.groupby('spout_no')[['tap_iron','tap_time_len']].agg(['mean','std','count']).round(2).to_string())
