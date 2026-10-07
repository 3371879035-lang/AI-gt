# -*- coding: utf-8 -*-
"""路线B: 生成结构异构的多个提交版本 (供采样测试集噪声)"""
import numpy as np, pandas as pd, warnings, os, zipfile
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import linprog
W=r'D:\AI+钢铁\work'; TE=r'D:\AI+钢铁\复赛_test'
z=np.load(W+r'\v2_bag_src.npz',allow_pickle=True)
mnames=list(z['models']); PI=z['PI']; PT=z['PT']; TI=z['TI']; TT=z['TT']; yI=z['yI']; yT=z['yT']; n=len(yI)
tpl=pd.read_csv(TE+r'\result_template(1).csv')
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def fit_l1(P,y):
    k,m=P.shape; c=np.r_[np.zeros(k+1),np.ones(m)]; Pn=P.T
    A=np.vstack([np.hstack([-Pn,-np.ones((m,1)),-np.eye(m)]),np.hstack([Pn,np.ones((m,1)),-np.eye(m)])])
    r=linprog(c,A_ub=A,b_ub=np.r_[-y,y],bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m,method='highs')
    return r.x[:k],r.x[k]
def cv_l1(P,y):
    out=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=1).split(y):
        w,b=fit_l1(P[:,tr],y[tr]); out[va]=P[:,va].T@w+b
    return out
def make(idx,name,outcsv):
    P=PI[idx]; Q=PT[idx]
    sI=cv_l1(P,yI); sT=cv_l1(Q,yT)
    wI,bI=fit_l1(P,yI); wT,bT=fit_l1(Q,yT)
    pI=np.maximum(TI[idx].T@wI+bI,1.0); pT=np.maximum(TT[idx].T@wT+bT,1.0)
    out=pd.DataFrame({'sample_id':tpl.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
    out.to_csv(TE+'\\\\'+outcsv,index=False,encoding='utf-8')
    sc=100-50*(wm(yI,sI)+wm(yT,sT))
    print('  %-22s 模型数%2d  OOF %.3f 分  -> %s'%(name,len(idx),sc,outcsv))
    print('     成员: %s'%', '.join(mnames[i] for i in idx))
    return sc
print('可用模型: %s'%', '.join(mnames)); print()
allsets={
 'V1_full':   [i for i in range(len(mnames))],
 'V2_catboost':[i for i,m in enumerate(mnames) if m.startswith('cat')],
 'V3_lightgbm':[i for i,m in enumerate(mnames) if m.startswith('lgbm') or m.startswith('xgb') or m=='histgb'],
 'V4_tree_mlp':[i for i,m in enumerate(mnames) if m not in ('knn',)],
 'V5_linear_poly':[i for i,m in enumerate(mnames) if m in ('ridge','lasso','poly2','poly2_id','knn','svr_rbf','kernel_ridge')],
}
res={}
for k,idx in allsets.items():
    if len(idx)<2: continue
    res[k]=make(idx,k,'result_%s.csv'%k.lower())
print()
best=max(res,key=res.get)
print('OOF 最好: %s (%.3f)'%(best,res[best]))
# 打包3个结构差异最大的
import hashlib
picks=['V2_catboost','V3_lightgbm','V1_full']
for pk in picks:
    src=TE+('\\\\result_%s.csv'%pk.lower())
    if not os.path.exists(src): continue
    zp=r'D:\AI+钢铁\submit_%s.zip'%pk.lower()
    if os.path.exists(zp): os.remove(zp)
    zz=zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED); zz.write(src,'result.csv'); zz.close()
    d=pd.read_csv(zipfile.ZipFile(zp).open('result.csv'))
    print('已打包 %s (OOF %.3f, sha %s)'%(zp,res[pk],hashlib.sha256(open(zp,'rb').read()).hexdigest()[:16]))
