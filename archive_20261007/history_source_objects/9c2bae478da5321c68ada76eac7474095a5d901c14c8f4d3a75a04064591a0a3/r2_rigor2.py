# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, lightgbm as lgb, warnings
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
R=r'D:\AI+钢铁\复赛数据'
tr=pd.read_csv(R+r'\复赛_train\train_samples.csv'); tf=pd.read_csv(R+r'\复赛_train\train_features.csv')
te=pd.read_csv(R+r'\复赛_test\test_samples.csv');  ef=pd.read_csv(R+r'\复赛_test\test_features.csv')
d=tr.merge(tf,on='sample_id').reset_index(drop=True); e=te.merge(ef,on='sample_id').reset_index(drop=True)
C=[c for c in tf.columns if c!='sample_id']
print('='*80); print('A) 对抗验证的差异来源 (单变量 AUC 与均值偏移)')
rows=[]
for c in C:
    a=d[c].values; b=e[c].values
    auc=roc_auc_score(np.r_[np.zeros(len(a)),np.ones(len(b))],np.r_[a,b])
    rows.append((c,auc,(b.mean()-a.mean())/a.std(),a.mean(),b.mean()))
r=pd.DataFrame(rows,columns=['feat','auc','shift_std','train_mean','test_mean']).sort_values('auc',ascending=False)
print(r.round(3).to_string(index=False))
Z=np.vstack([d[C].values,e[C].values]); lab=np.r_[np.zeros(len(d)),np.ones(len(e))]
m=lgb.LGBMClassifier(n_estimators=300,num_leaves=15,learning_rate=0.05,verbose=-1).fit(Z,lab)
imp=pd.Series(m.feature_importances_,index=C).sort_values(ascending=False)
print('\n   对抗模型重要性 Top8:', ', '.join('%s:%d'%(k,v) for k,v in imp.head(8).items()))
print()
print('='*80); print('B) 校准后的功效分析: Ridge 交叉验证 R2 (低方差统计量)')
Xs=(d[C].values-d[C].values.mean(0))/d[C].values.std(0)
def cv_ridge(X,y):
    return cross_val_score(RidgeCV(alphas=np.logspace(-2,4,25)),X,y,cv=KFold(5,shuffle=True,random_state=0),scoring='r2').mean()
obs_iron=cv_ridge(Xs,d.tap_iron.values); obs_time=cv_ridge(Xs,d.tap_time_len.values)
rng=np.random.RandomState(1)
null_i=[cv_ridge(Xs,rng.permutation(d.tap_iron.values)) for _ in range(10)]
print('   tap_iron  : 观测 R2=%+.5f ; 置换零分布 %.5f +- %.5f  => z=%+.2f'%(obs_iron,np.mean(null_i),np.std(null_i),(obs_iron-np.mean(null_i))/np.std(null_i)))
print('   tap_time  : 观测 R2=%+.5f ; 置换零分布 %.5f +- %.5f  => z=%+.2f'%(obs_time,np.mean(null_i),np.std(null_i),(obs_time-np.mean(null_i))/np.std(null_i)))
print('\n   若真实存在线性信号, 本统计量的检出率:')
for r2 in [0.005,0.01,0.02,0.05]:
    hit=0; vals=[]
    for s in range(10):
        w=rng.normal(size=Xs.shape[1]); f=Xs@w; f=(f-f.mean())/f.std()
        yv=f*np.sqrt(r2)+rng.normal(size=len(f))*np.sqrt(1-r2)
        v=cv_ridge(Xs,yv); vals.append(v); hit+= (v>max(np.mean(null_i),0)+0.5*np.std(null_i))
    print('     真实R2=%.1f%% -> 观测CV R2 均值 %+.4f, 检出 %d/10'%(r2*100,np.mean(vals),hit))
print()
print('='*80); print('C) 常数预测(中位数)在 322 样本测试集上的分数自助分布')
def wmape(y,c): return np.abs(y-c).sum()/np.abs(y).sum()
ci=np.median(d.tap_iron.values); ct=np.median(d.tap_time_len.values)
sc=[]
for s in range(2000):
    idx=rng.randint(0,len(d),322)
    yi=d.tap_iron.values[idx]; yt=d.tap_time_len.values[idx]
    sc.append(100*(1-0.5*wmape(yi,ci)-0.5*wmape(yt,ct)))
sc=np.array(sc)
print('   期望分 %.2f, 标准差 %.2f, 5%%~95%% 区间 [%.2f, %.2f]'%(sc.mean(),sc.std(),np.percentile(sc,5),np.percentile(sc,95)))
print('   基准线 80 分的达标概率 %.3f'%(sc>=80).mean())
print()
print('   若测试标签整体水平漂移 d, 分数损失约:'); 
for dd in [0.02,0.05,0.10]:
    yy=d.tap_iron.values*(1+dd); s2=100*(1-0.5*wmape(yy,ci)-0.5*wmape(d.tap_time_len.values,ct))
    print('     水平 +%.0f%% -> %.2f 分;  -%.0f%% -> %.2f 分'%(dd*100,100*(1-0.5*wmape(yy,ci)-0.5*wmape(d.tap_time_len.values,ct)),dd*100,100*(1-0.5*wmape(d.tap_iron.values*(1-dd),ci)-0.5*wmape(d.tap_time_len.values,ct))))
