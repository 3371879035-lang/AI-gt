# -*- coding: utf-8 -*-
"""复赛合成数据的严格检验: 对抗验证 / 置换检验 / 功效分析 / 超参搜索 / 分数自助分布"""
import numpy as np, pandas as pd, lightgbm as lgb, warnings
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
warnings.filterwarnings('ignore')
R=r'D:\AI+钢铁\复赛数据'
tr=pd.read_csv(R+r'\复赛_train\train_samples.csv'); tf=pd.read_csv(R+r'\复赛_train\train_features.csv')
te=pd.read_csv(R+r'\复赛_test\test_samples.csv');  ef=pd.read_csv(R+r'\复赛_test\test_features.csv')
d=tr.merge(tf,on='sample_id').reset_index(drop=True); e=te.merge(ef,on='sample_id').reset_index(drop=True)
C=[c for c in tf.columns if c!='sample_id']
X=d[C].values; y=d.tap_iron.values; t=d.tap_time_len.values

print('='*78)
print('1) 对抗验证: 能否区分 train / test 特征分布 (AUC=0.5 表示同分布)')
Z=np.vstack([d[C].values,e[C].values]); lab=np.r_[np.zeros(len(d)),np.ones(len(e))]
auc=cross_val_score(lgb.LGBMClassifier(n_estimators=200,num_leaves=15,learning_rate=0.05,verbose=-1),
                    Z,lab,cv=StratifiedKFold(5,shuffle=True,random_state=0),scoring='roc_auc')
print('   AUC = %.4f (+-%.4f)  -> %s'%(auc.mean(),auc.std(),'同分布(无区分度)' if auc.mean()<0.60 else '分布存在差异'))
# 特征相关结构对比
A=d[C].corr().values; B=e[C].corr().values
iu=np.triu_indices_from(A,1)
print('   特征间相关结构 元素相关 = %.3f (初赛快照做同样对比时远低)'%np.corrcoef(A[iu],B[iu])[0,1])

print()
print('='*78)
print('2) 超参数搜索: 能否找到任何比均值更好的模型 (5折CV R2, 目标=标签)')
def cv_r2(X,y,params):
    kf=KFold(5,shuffle=True,random_state=0)
    return cross_val_score(lgb.LGBMRegressor(**params),X,y,cv=kf,scoring='r2').mean()
rng=np.random.RandomState(0); best={}
for tgt,yv in [('tap_iron',y),('tap_time_len',t)]:
    res=[]
    for i in range(25):
        p=dict(objective='l2',n_estimators=int(rng.choice([100,300,800])),learning_rate=float(rng.choice([0.01,0.03,0.1])),
               num_leaves=int(rng.choice([3,4,7,15,31])),min_child_samples=int(rng.choice([5,20,50,100])),
               subsample=float(rng.choice([0.6,0.8,1.0])),colsample_bytree=float(rng.choice([0.3,0.6,1.0])),
               reg_lambda=float(rng.choice([0.0,1.0,10.0])),verbose=-1)
        res.append((cv_r2(X,yv,p),p))
    res.sort(key=lambda z:-z[0]); best[tgt]=res[0]
    print('   %-13s 最好 CV R2 = %+.4f   (25 组随机超参中最优; 均值基线 R2=0)'%(tgt,res[0][0]))
    print('      top3 R2: '+' | '.join('%+.4f'%r[0] for r in res[:3]))

print()
print('='*78)
print('3) 置换检验(零假设=特征与标签无关): 观测CV R2 是否显著偏离零分布')
p0=dict(objective='l2',n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=20,verbose=-1)
for tgt,yv in [('tap_iron',y),('tap_time_len',t)]:
    obs=cv_r2(X,yv,p0)
    null=[cv_r2(X,rng.permutation(yv),p0) for _ in range(8)]
    print('   %-13s 观测 R2=%+.4f ; 置换零分布 mean=%+.4f sd=%.4f -> z=%+.2f'%(tgt,obs,np.mean(null),np.std(null),(obs-np.mean(null))/max(np.std(null),1e-9)))

print()
print('='*78)
print('4) 功效分析: 若真实存在 R2 = 1%/2%/5% 的(线性)信号, 我们能否检出')
Xs=(X-X.mean(0))/X.std(0)
for r2 in [0.01,0.02,0.05]:
    det=[];vals=[]
    for s in range(5):
        w=rng.normal(size=Xs.shape[1]); f=Xs@w; f=f/f.std()
        yv=f*np.sqrt(r2)+rng.normal(size=len(f))*np.sqrt(1-r2)
        v=cv_r2(Xs,yv,p0); vals.append(v); det.append(v>0.005)
    print('   真实R2=%.0f%% -> 检出率 %d/5, CV R2 均值 %+.4f (95%%分位 %.4f)'%(r2*100,sum(det),np.mean(vals),np.percentile(vals,95)))
