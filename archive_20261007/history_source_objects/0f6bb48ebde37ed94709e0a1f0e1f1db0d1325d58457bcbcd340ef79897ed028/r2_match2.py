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
# 初赛各集合的 特征快照(最后一完整小时)
snap={}
for nm,df in [('train',otr),('test_b',tb),('test_a',ta),('test_c',tc)]:
    df=df.sort_values('reference_time').reset_index(drop=True)
    X=build_feats(df,df,op,bc,['op','bc'])
    X.columns=[c.replace('op1_','').replace('bcL_','') for c in X.columns]
    snap[nm]=df.join(X)
# 只用5个变料特征做最近邻匹配(这些特征均值/方差几乎一致)
BCC5=BCC
for nm in ['train','test_b','test_a','test_c']:
    S=snap[nm]
    A=S[BCC5].values; B=d2[BCC5].values
    from sklearn.neighbors import NearestNeighbors
    nn=NearestNeighbors(n_neighbors=1).fit(A); dist,idx=nn.kneighbors(B)
    print('复赛train -> 初赛%-7s : NN距离(5维变料,标准化后) 中位 %.4f 1%%分位 %.4f 最小 %.4f'%(nm,np.median(dist),np.percentile(dist,1),dist.min()))
print()
# 精确匹配(变料5特征, 1e-6)
S=snap['train']
key=['pig','all_quality','consumption','fuel_rate','coke_rate']
m=pd.merge(d2[['sample_id']+key], S[['sample_id']+key], on=key, how='left', suffixes=('_r2','_c1'))
print('变料5特征精确匹配上的样本数: %d / %d'%(m.sample_id_c1.notna().sum(), len(m)))
if m.sample_id_c1.notna().sum()>100:
    mm=m.dropna(subset=['sample_id_c1']).merge(otr[['sample_id','tap_iron','tap_time_len','spout_no','reference_time']],left_on='sample_id_c1',right_on='sample_id')
    mm2=mm.merge(d2[['sample_id_r2','tap_iron','tap_time_len']],on='sample_id_r2',suffixes=('_c1','_r2'))
    print('  匹配对标签相关: iron %.3f  time %.3f   完全相等比例 %.3f'%(np.corrcoef(mm2.tap_iron_c1,mm2.tap_iron_r2)[0,1],np.corrcoef(mm2.tap_time_len_c1,mm2.tap_time_len_r2)[0,1],np.mean(np.abs(mm2.tap_iron_c1-mm2.tap_iron_r2)<1e-6)))
