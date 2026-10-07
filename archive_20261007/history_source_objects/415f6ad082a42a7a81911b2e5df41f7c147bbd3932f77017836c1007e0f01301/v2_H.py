# -*- coding: utf-8 -*-
"""V2: 二阶交互结构深挖 + 浅树调参 + 校准检验"""
import numpy as np, pandas as pd, warnings, itertools, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import r2_score
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values; yI=d.tap_iron.values; yT=d.tap_time_len.values; n=len(d)
kf=KFold(5,shuffle=True,random_state=0)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
print('--- 1) 线性预测 + 一维非线性校准 (检验 g(linear) 型生成) ---')
r=cross_val_predict(make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,15))),X,yI,cv=kf)
print('   Ridge OOF R2=%.4f WMAPE=%.5f'%(r2_score(yI,r),wm(yI,r)))
for nm,f in [('isotonic',IsotonicRegression(out_of_bounds='clip')),('quadratic',None)]:
    oof=np.zeros(n)
    for tr,va in kf.split(X):
        if f is None:
            z=np.c_[r[tr],r[tr]**2]; m=LinearRegression().fit(z,yI[tr]); oof[va]=m.predict(np.c_[r[va],r[va]**2])
        else:
            m=f.fit(r[tr],yI[tr]); oof[va]=m.predict(r[va])
    print('   Ridge+%s 校准: R2=%.4f WMAPE=%.5f'%(nm,r2_score(yI,oof),wm(yI,oof)))
print()
print('--- 2) 浅树调参 (depth=2/3, 更低学习率更多树) ---')
for md,lr,nt in [(2,0.03,2000),(2,0.02,3000),(3,0.02,3000),(2,0.05,1500),(3,0.03,2000)]:
    m=lgb.LGBMRegressor(objective='l2',n_estimators=nt,learning_rate=lr,num_leaves=8,max_depth=md,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,verbose=-1,n_jobs=4,random_state=0)
    p=cross_val_predict(m,X,yI,cv=kf)
    print('   depth=%d lr=%.2f n=%d -> R2=%.4f WMAPE=%.5f'%(md,lr,nt,r2_score(yI,p),wm(yI,p)),flush=True)
print()
print('--- 3) 显式二阶特征 + 浅树 / 线性 ---')
inter=[];names=[]
for a,b in itertools.combinations(range(len(C)),2):
    inter.append(X[:,a]*X[:,b]); names.append('%s*%s'%(C[a],C[b]))
inter=np.array(inter).T
X2=np.hstack([X,inter])
print('   二阶特征矩阵 %s'%str(X2.shape))
p=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=8,max_depth=2,subsample=0.8,colsample_bytree=0.6,verbose=-1,n_jobs=4,random_state=0),X2,yI,cv=kf)
print('   浅树(含显式交互) R2=%.4f WMAPE=%.5f'%(r2_score(yI,p),wm(yI,p)),flush=True)
print()
print('--- 4) linear_tree 模式 ---')
for md in [2,3]:
    m=lgb.LGBMRegressor(objective='l2',n_estimators=600,learning_rate=0.03,num_leaves=15,max_depth=md,min_child_samples=40,linear_tree=True,verbose=-1,n_jobs=4,random_state=0)
    p=cross_val_predict(m,X,yI,cv=kf)
    print('   linear_tree depth=%d -> R2=%.4f WMAPE=%.5f'%(md,r2_score(yI,p),wm(yI,p)),flush=True)
