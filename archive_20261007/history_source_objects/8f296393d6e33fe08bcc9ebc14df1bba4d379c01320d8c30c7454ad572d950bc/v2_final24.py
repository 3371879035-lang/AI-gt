# -*- coding: utf-8 -*-
"""最终: 24模型 L1堆叠 -> 提交包"""
import numpy as np, pandas as pd, warnings, os, zipfile, hashlib
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import linprog
W=r'D:\AI+钢铁\work'; TE=r'D:\AI+钢铁\复赛_test'
z=np.load(W+r'\v2_routeA_src.npz',allow_pickle=True)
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
sI=cv_l1(PI,yI); sT=cv_l1(PT,yT)
print('24模型 L1堆叠 OOF: iron %.5f  time %.5f  -> %.3f 分'%(wm(yI,sI),wm(yT,sT),100-50*(wm(yI,sI)+wm(yT,sT))))
wI,bI=fit_l1(PI,yI); wT,bT=fit_l1(PT,yT)
print('iron 权重Top6:',', '.join('%s=%.3f'%(mnames[k],wI[k]) for k in np.argsort(-wI)[:6] if wI[k]>1e-4))
print('time 权重Top6:',', '.join('%s=%.3f'%(mnames[k],wT[k]) for k in np.argsort(-wT)[:6] if wT[k]>1e-4))
pI=np.maximum(TI.T@wI+bI,1.0); pT=np.maximum(TT.T@wT+bT,1.0)
out=pd.DataFrame({'sample_id':tpl.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
out.to_csv(TE+r'\result.csv',index=False,encoding='utf-8')
zp=r'D:\AI+钢铁\bf_tap_predict_round2.zip'
if os.path.exists(zp): os.remove(zp)
zz=zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED); zz.write(TE+r'\result.csv','result.csv'); zz.close()
print()
print('已写 %s'%(TE+r'\result.csv'))
print('已打包 %s (%d bytes)  内容 %s'%(zp,os.path.getsize(zp),zipfile.ZipFile(zp).namelist()))
print('sample_id 与模板一致:',list(out.sample_id)==list(tpl.sample_id),'| 无缺失/重复:',out.isna().sum().sum()==0 and not out.sample_id.duplicated().any())
print('sha256:',hashlib.sha256(open(zp,'rb').read()).hexdigest()[:32])
# 与上一版对比
old=pd.read_csv(r'D:\AI+钢铁\复赛_test\result_%s.csv'%'v1_full')
for c in ['pred_tap_iron','pred_tap_time_len']:
    print('与V1版差异 %s: 平均|Δ|=%.3f 相关=%.6f'%(c,np.abs(out[c]-old[c]).mean(),np.corrcoef(out[c],old[c])[0,1]))
