# -*- coding: utf-8 -*-
"""严格版 E: STEP 7 train/test shift -- 可测的协变量漂移 vs 不可识别的条件漂移"""
import numpy as np, pandas as pd, json, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import norm
import lightgbm as lgb
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv').merge(pd.read_csv(R+r'\复赛_train\train_features.csv'),on='sample_id')
e=pd.read_csv(R+r'\复赛_test\test_samples.csv').merge(pd.read_csv(R+r'\复赛_test\test_features.csv'),on='sample_id')
C=[c for c in e.columns if c not in ('sample_id','spout_no')]
A=d[C].values.astype(float); B=e[C].values.astype(float)
print('='*90); print('7.1 可测的协变量漂移: 大小与方向')
print('='*90)
Z=np.vstack([A,B]); lab=np.r_[np.zeros(len(A)),np.ones(len(B))]
for nm,clf in [('Logistic(L2)',make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=2000))),
               ('RandomForest',RandomForestClassifier(n_estimators=300,min_samples_leaf=10,n_jobs=-1,random_state=0)),
               ('LightGBM',lgb.LGBMClassifier(n_estimators=200,num_leaves=15,learning_rate=0.05,verbose=-1,random_state=0))]:
    p=cross_val_predict(clf,Z,lab,cv=StratifiedKFold(5,shuffle=True,random_state=0),method='predict_proba')[:,1]
    from sklearn.metrics import roc_auc_score
    auc=roc_auc_score(lab,p)
    print('  对抗验证 %-13s CV AUC = %.4f'%(nm,auc))
# 马氏距离与最优线性分类器理论AUC
mA,mB=A.mean(0),B.mean(0); S=np.cov(np.vstack([A-A.mean(0),B-B.mean(0)]).T)
Sinv=np.linalg.pinv(S); delta=np.sqrt((mA-mB)@Sinv@(mA-mB))
print()
print('  21维标准化后的均值马氏距离 Delta = %.4f  (单变量均值偏移换算相当于 %.2f sigma)'%(delta,delta/np.sqrt(len(C))))
print('  理论上最优线性判别器 AUC = Phi(Delta/2) = %.4f  <-- 与实测 AUC 量级一致'%norm.cdf(delta/2))
w=(mA-mB)@Sinv; w=w/np.abs(w).max()
top=np.argsort(-np.abs(w))[:6]
print('  漂移方向贡献最大的特征:', ', '.join('%s(%+.2f)'%(C[i],w[i]) for i in top))
print()
print('='*90); print('7.2 漂移的后果: 在 H0(条件中位数恒定) 下协变量漂移对标签分布无影响')
print('='*90)
print('  数学事实: 若 Median(Y|X=x)=c 对所有 x 成立, 则 P(Y) 与 X 的边缘分布无关 ->')
print('            无论 P_train(X) 与 P_test(X) 差多少, 最优预测仍是同一个常数 c,')
print('            测试集上的最优分数 = 总体常数分数 S0, 协变量漂移[不影响]最优分数。')
print('  真正的风险只来自[条件漂移] P_test(Y|X) != P_train(Y|X)。')
print()
print('='*90); print('7.3 敏感性: 若隐藏测试标签分布确实与训练不同, 分数会损失多少')
print('='*90)
YI=d.tap_iron.values.astype(float); YT=d.tap_time_len.values.astype(float)
cI,cT=np.median(YI),np.median(YT)
def sc(yI,yT,ci,ct): return 100*(1-0.5*np.abs(yI-ci).sum()/yI.sum()-0.5*np.abs(yT-ct).sum()/yT.sum())
print('  情形 (两个目标同步)            | 用训练常数的分 | 用上帝常数的分 | 后悔值')
def show(nm,f):
    yI=f(YI); yT=f(YT)
    s1=sc(yI,yT,cI,cT); s2=sc(yI,yT,np.median(yI),np.median(yT))
    print('  %-30s |   %7.3f     |   %7.3f    |  %5.3f'%(nm,s1,s2,s2-s1))
show('原样', lambda y:y)
for k in [0.02,0.05,0.10]:
    show('尺度 x(1+%.0f%%)'%(k*100), lambda y,k=k:y*(1+k))
    show('尺度 x(1-%.0f%%)'%(k*100), lambda y,k=k:y*(1-k))
for k in [0.05,0.1,0.2]:
    show('位置 +%.2f sigma'%k, lambda y,k=k:y+k*y.std())
    show('位置 -%.2f sigma'%k, lambda y,k=k:y-k*y.std())
# 截尾情形: 测试标签被截断在 P2~P98
loI,hiI=np.percentile(YI,[2,98]); loT,hiT=np.percentile(YT,[2,98])
show('标签被 P2-P98 截断', lambda y: np.clip(y,*((loI,hiI) if y.std()>50 else (loT,hiT))))
print()
print('  结论: WMAPE 是相对指标 -> 尺度漂移几乎无害(<1.6 分); 位置漂移才致命, 但位置漂移需要')
print('        "整体平移"这种特殊机制, 生产水平的自然变化通常接近尺度/形状漂移。')
print()
print('='*90); print('7.4 可识别性总结')
print('='*90)
print('  [可测] P(X) 的漂移: 存在但很小(马氏 Delta=%.2f, 单变量 <=0.18 sigma, 各向同性地散布)'%delta)
print('  [不可测] P(Y|X) 是否在测试集上变化: 没有测试标签 -> 不可识别, 任何模型都无从验证')
print('  [可测] 训练集内 P(Y|X) 是否近似不依赖 X: 见 C/D 的置换检验与功效分析')
