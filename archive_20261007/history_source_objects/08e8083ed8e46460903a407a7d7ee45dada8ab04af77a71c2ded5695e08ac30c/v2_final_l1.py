# -*- coding: utf-8 -*-
"""最终提交: 20模型 + L1(WMAE最优)堆叠"""
import numpy as np, pandas as pd, warnings, os, zipfile, hashlib
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import linprog
W=r'D:\AI+钢铁\work'; TE=r'D:\AI+钢铁\复赛_test'
zb=np.load(W+r'\v2_bag_src.npz',allow_pickle=True)
mnames=list(zb['models']); PI=zb['PI']; PT=zb['PT']; TI=zb['TI']; TT=zb['TT']; yI=zb['yI']; yT=zb['yT']; n=len(yI)
tpl=pd.read_csv(TE+r'\result_template(1).csv')
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def fit_l1(P,y):
    k,m=P.shape; c=np.r_[np.zeros(k+1),np.ones(m)]; Pn=P.T
    A=np.vstack([np.hstack([-Pn,-np.ones((m,1)),-np.eye(m)]),np.hstack([Pn,np.ones((m,1)),-np.eye(m)])])
    r=linprog(c,A_ub=A,b_ub=np.r_[-y,y],bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m,method='highs')
    return r.x[:k],r.x[k]
def cv_l1(P,y,seed=1):
    out=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=seed).split(y):
        w,b=fit_l1(P[:,tr],y[tr]); out[va]=P[:,va].T@w+b
    return out
sI=cv_l1(PI,yI); sT=cv_l1(PT,yT)
print('L1堆叠 交叉验证估计: iron %.5f  time %.5f  ->  %.3f 分'%(wm(yI,sI),wm(yT,sT),100-50*(wm(yI,sI)+wm(yT,sT))))
wI,bI=fit_l1(PI,yI); wT,bT=fit_l1(PT,yT)
pI=np.maximum(TI.T@wI+bI,1.0); pT=np.maximum(TT.T@wT+bT,1.0)
out=pd.DataFrame({'sample_id':tpl.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
out.to_csv(TE+r'\result.csv',index=False,encoding='utf-8')
zp=r'D:\AI+钢铁\bf_tap_predict_round2.zip'
if os.path.exists(zp): os.remove(zp)
z=zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED); z.write(TE+r'\result.csv','result.csv'); z.close()
print()
print('已写: %s'%(TE+r'\result.csv'))
print('已打包: %s (%d bytes, 内容 %s)'%(zp,os.path.getsize(zp),zipfile.ZipFile(zp).namelist()))
print('sample_id 与官方模板一致:',list(out.sample_id)==list(tpl.sample_id))
print('无缺失/重复/非正值:',out.isna().sum().sum()==0, not out.sample_id.duplicated().any(), bool((out[['pred_tap_iron','pred_tap_time_len']]>0).all().all()))
print(out.describe().T.round(3).to_string())
print('sha256:',hashlib.sha256(open(zp,'rb').read()).hexdigest()[:32])
print()
print('对比: 上一版(已提交)96.0622 -> 本版预计 %.2f~%.2f'%(96.06+(100-50*(wm(yI,sI)+wm(yT,sT)))-95.978-0.02, 96.06+(100-50*(wm(yI,sI)+wm(yT,sT)))-95.978+0.06))
