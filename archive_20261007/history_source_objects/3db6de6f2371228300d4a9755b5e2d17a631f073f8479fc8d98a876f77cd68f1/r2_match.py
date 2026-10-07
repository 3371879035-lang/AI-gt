import pandas as pd, numpy as np, sys
sys.path.insert(0,r'D:\AI+钢铁\work')
from baseline_v1 import load, OPC, BCC
from ablation import build_feats
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
R=r'D:\AI+钢铁\复赛数据'
tr2=pd.read_csv(R+r'\复赛_train\train_samples.csv'); tf2=pd.read_csv(R+r'\复赛_train\train_features.csv')
d2=tr2.merge(tf2,on='sample_id')
otr,ta,tb,tc,op,bc,hi=load()
otr=otr.sort_values('reference_time').reset_index(drop=True)
X1=build_feats(otr,otr,op,bc,['op','bc'])
opc=[c for c in X1.columns if c.startswith('op1_')]
bcc=[c for c in X1.columns if c.startswith('bcL_')]
print('--- 初赛样本级快照(最后一完整小时) vs 复赛特征 的描述统计 ---')
cmp=pd.DataFrame({'初赛_mean':X1[opc+bcc].mean(),'复赛_mean':d2[OPC+BCC].mean(),
                  '初赛_std':X1[opc+bcc].std(),'复赛_std':d2[OPC+BCC].std()})
cmp.index=[i.replace('op1_','').replace('bcL_','') for i in cmp.index]
print(cmp.round(3).to_string())
print()
# 最近邻匹配: 复赛样本 -> 初赛样本
from sklearn.preprocessing import StandardScaler
A=StandardScaler().fit_transform(X1[opc+bcc].fillna(X1[opc+bcc].median()))
B=StandardScaler().fit_transform(d2[OPC+BCC])
from sklearn.neighbors import NearestNeighbors
nn=NearestNeighbors(n_neighbors=1).fit(A)
dist,idx=nn.kneighbors(B)
print('复赛样本到最近初赛样本的距离(21维标准化): 中位 %.2f  最小 %.2f  1%%分位 %.2f'%(np.median(dist),dist.min(),np.percentile(dist,1)))
print('距离<1 的样本占比 %.3f, <0.3 占比 %.3f'%((dist<1).mean(),(dist<0.3).mean()))
# 若近似1:1, 检查标签一致性
if (dist<1).mean()>0.5:
    m=dist.ravel()<1
    L1=otr.tap_iron.values[idx.ravel()][m]; L2=d2.tap_iron.values[m]
    print('匹配上的样本: %d, 标签相关 %.3f, 完全相等比例 %.3f'%(m.sum(),np.corrcoef(L1,L2)[0,1],np.mean(np.abs(L1-L2)<1e-6)))
