import pandas as pd, numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
import lightgbm as lgb
pd.set_option('display.width',250)
R=r'D:\AI+钢铁\复赛数据'
tr=pd.read_csv(R+r'\复赛_train\train_samples.csv'); tf=pd.read_csv(R+r'\复赛_train\train_features.csv')
d=tr.merge(tf,on='sample_id').reset_index(drop=True)
cols=[c for c in tf.columns if c!='sample_id']
X=d[cols].values; yi=d.tap_iron.values; yt=d.tap_time_len.values
kf=KFold(5,shuffle=True,random_state=0)
print('--- 线性/小模型 5折CV R2 ---')
for nm,y in [('tap_iron',yi),('tap_time_len',yt)]:
    for mn,mod in [('Ridge',RidgeCV(alphas=np.logspace(-3,3,13))),
                   ('RF10',RandomForestRegressor(n_estimators=300,max_depth=6,min_samples_leaf=20,n_jobs=-1,random_state=0)),
                   ('LGB_small',lgb.LGBMRegressor(objective='l2',n_estimators=120,num_leaves=4,learning_rate=0.05,min_child_samples=100,verbose=-1))]:
        s=cross_val_score(mod,X,y,cv=kf,scoring='r2')
        print('  %-10s %-12s R2=%.4f (+-%.4f)'%(nm,mn,s.mean(),s.std()))
print()
print('--- 原始初赛数据中 op1_*/bcL_* 特征与标签的相关(对照) ---')
import sys; sys.path.insert(0,r'D:\AI+钢铁\work')
from baseline_v1 import load
otr,ta,tb,tc,op,bc,hi=load()
Xo=__import__('ablation').build_feats(otr.sort_values('reference_time').reset_index(drop=True),otr.sort_values('reference_time').reset_index(drop=True),op,bc,['op','bc'])
oo=pd.concat([Xo,otr.sort_values('reference_time').reset_index(drop=True)[['tap_iron','tap_time_len']]],axis=1)
c1=oo.corr(numeric_only=True)['tap_iron'].drop(['tap_iron','tap_time_len']).abs()
print('初赛原特征 |corr| 中位/最大: %.3f / %.3f'%(c1.median(),c1.max()))
c2=d[cols+['tap_iron']].corr()['tap_iron'].drop('tap_iron').abs()
print('复赛特征    |corr| 中位/最大: %.3f / %.3f'%(c2.median(),c2.max()))
print()
print('--- 标签分布对比(初赛训练集 vs 复赛训练集) ---')
q=[0,.01,.05,.25,.5,.75,.95,.99,1]
cmp=pd.DataFrame({'初赛_iron':otr.tap_iron.quantile(q).values,'复赛_iron':d.tap_iron.quantile(q).values,
                  '初赛_time':otr.tap_time_len.quantile(q).values,'复赛_time':d.tap_time_len.quantile(q).values},index=q)
print(cmp.round(2).to_string())
