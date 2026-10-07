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
snap={}
for nm,df in [('train',otr),('test_a',ta),('test_b',tb),('test_c',tc)]:
    df=df.sort_values('reference_time').reset_index(drop=True)
    X=build_feats(df,df,op,bc,['op','bc'])
    X.columns=[c.replace('op1_','').replace('bcL_','') for c in X.columns]
    snap[nm]=df.join(X)
print('=== 1) 排序后数值多重集比较: 复赛train vs 初赛快照 (最大绝对差 / 均值绝对差) ===')
for nm in ['train','test_a','test_b','test_c']:
    S=snap[nm]; rows=[]
    for c in OPC+BCC:
        a=np.sort(d2[c].values); b=np.sort(S[c].dropna().values)
        if len(a)!=len(b): rows.append((c,np.nan,np.nan,len(a),len(b))); continue
        rows.append((c,np.abs(a-b).max(),np.abs(a-b).mean(),len(a),len(b)))
    r=pd.DataFrame(rows,columns=['feat','max_abs_diff','mean_abs_diff','n_r2','n_c1']).set_index('feat')
    print(' * %-8s: op特征 max|diff| 中位 %.3f | 变料特征 max|diff| 中位 %.3f'%(nm,r.loc[OPC,'max_abs_diff'].median(),r.loc[BCC,'max_abs_diff'].median()))
print()
print('=== 2) 变料5特征 排序后逐点差值 ===')
S=snap['train']
for c in BCC:
    a=np.sort(d2[c].values); b=np.sort(S[c].dropna().values)
    print('  %-12s 最大差 %.6f  均值差 %.6f  相对 %.4f%%'%(c,np.abs(a-b).max(),np.abs(a-b).mean(),100*np.abs(a-b).mean()/np.abs(b).mean()))
print()
print('=== 3) 复赛train 最近邻匹配初赛train(5维变料) 后 标签一致性 ===')
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
A=StandardScaler().fit_transform(S[BCC].values); B=StandardScaler().fit_transform(d2[BCC].values)
dist,idx=NearestNeighbors(n_neighbors=1).fit(A).kneighbors(B)
lab1=S.tap_iron.values[idx.ravel()]; lab2=d2.tap_iron.values
print('  距离: 中位 %.3f 最小 %.4f | 标签相关 iron %.3f time %.3f | 完全相等比例 %.4f'%(
    np.median(dist),dist.min(),np.corrcoef(lab1,lab2)[0,1],np.corrcoef(S.tap_time_len.values[idx.ravel()],d2.tap_time_len.values)[0,1],np.mean(np.abs(lab1-lab2)<1e-9)))
print()
print('=== 4) 复赛test 与 初赛各集合 的最近邻距离(21维全部特征) ===')
X1_full=build_feats(snap['train'],snap['train'],op,bc,['op','bc']); 
scaler=StandardScaler()
for nm in ['train','test_a','test_b','test_c']:
    S2=snap[nm]
    Xa=scaler.fit_transform(S2[OPC+BCC].values); Xb=scaler.transform(e2[OPC+BCC].values)
    dist,idx=NearestNeighbors(n_neighbors=1).fit(Xa).kneighbors(Xb)
    print('  复赛test -> 初赛%-7s : NN距离 中位 %.2f 1%%分位 %.2f 最小 %.2f'%(nm,np.median(dist),np.percentile(dist,1),dist.min()))
