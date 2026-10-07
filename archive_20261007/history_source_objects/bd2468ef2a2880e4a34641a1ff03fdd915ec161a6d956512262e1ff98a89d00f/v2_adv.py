# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
e=pd.read_csv(TE+r'\test_samples(1).csv').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in e.columns if c not in ('sample_id','spout_no')]
A=d[C].values; B=e[C].values
Z=np.vstack([A,B]); lab=np.r_[np.zeros(len(A)),np.ones(len(B))]
p=cross_val_predict(lgb.LGBMClassifier(n_estimators=300,num_leaves=15,learning_rate=0.05,verbose=-1),Z,lab,cv=StratifiedKFold(5,shuffle=True,random_state=0),method='predict_proba')[:,1]
print('对抗验证 AUC = %.4f  (0.5=同分布)'%roc_auc_score(lab,p))
print('各特征均值偏移(以训练sd为单位):')
sh=pd.Series((B.mean(0)-A.mean(0))/A.std(0),index=C).sort_values(key=abs,ascending=False)
print('  '+' | '.join('%s%+.2f'%(k,v) for k,v in sh.head(6).items()))
sc=StandardScaler().fit(A); As,Bs=sc.transform(A),sc.transform(B)
nn=NearestNeighbors(n_neighbors=1).fit(As); dist,_=nn.kneighbors(Bs)
print('测试->训练最近邻距离 中位 %.3f (V1 时约 0.65, 随机切分零分布约 0.27)'%np.median(dist))
