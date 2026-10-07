# -*- coding: utf-8 -*-
"""冲刺: 深度网络(多任务) + 异构GBDT -> L1堆叠 -> result.csv
   中途逐步保存, 避免中断丢失"""
import numpy as np, pandas as pd, warnings, time, os, json, torch, torch.nn as nn
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linprog
import lightgbm as lgb
torch.set_num_threads(8)
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(np.float32); Xe=e[C].values.astype(np.float32)
yI=d.tap_iron.values.astype(np.float64); yT=d.tap_time_len.values.astype(np.float64); n=len(X)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
splits=list(KFold(5,shuffle=True,random_state=0).split(X))
z0=np.load(W+r'\v2_bag_src.npz',allow_pickle=True)
mnames=list(z0['models']); PI=[a.copy() for a in z0['PI']]; PT=[a.copy() for a in z0['PT']]
TI=[a.copy() for a in z0['TI']]; TT=[a.copy() for a in z0['TT']]
print('已有基模型 %d 个'%len(mnames),flush=True)
class Net(nn.Module):
    def __init__(self,dim,h=(256,256,128),p=0.10):
        super().__init__()
        L=[]; prev=dim
        for hh in h:
            L+= [nn.Linear(prev,hh), nn.BatchNorm1d(hh), nn.GELU(), nn.Dropout(p)]
            prev=hh
        self.body=nn.Sequential(*L); self.head=nn.Linear(prev,2)
    def forward(self,x): return self.head(self.body(x))
def train_nn(Xtr,ytr2,Xva,Xte,seed,loss='mse',epochs=320,bs=128,lr=1.2e-3,h=(256,256,128),p=0.1):
    torch.manual_seed(seed); np.random.seed(seed)
    sc=StandardScaler().fit(Xtr); A=torch.tensor(sc.transform(Xtr),dtype=torch.float32)
    B=torch.tensor(sc.transform(Xva),dtype=torch.float32); Cc=torch.tensor(sc.transform(Xte),dtype=torch.float32)
    mu=ytr2.mean(0); sd=ytr2.std(0); Yt=torch.tensor((ytr2-mu)/sd,dtype=torch.float32)
    net=Net(A.shape[1],h,p); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    lossf=nn.MSELoss() if loss=='mse' else nn.SmoothL1Loss(beta=0.5)
    m=A.shape[0]
    for ep in range(epochs):
        net.train(); perm=torch.randperm(m)
        for i in range(0,m,bs):
            idx=perm[i:i+bs]
            if len(idx)<2: continue
            opt.zero_grad(); l=lossf(net(A[idx]),Yt[idx]); l.backward(); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        pv=(net(B).numpy()*sd+mu); pt=(net(Cc).numpy()*sd+mu)
    return pv[:,0],pv[:,1],pt[:,0],pt[:,1]
t0=time.time()
NEW=[('nn_mse_a',dict(loss='mse',h=(256,256,128),epochs=320),(0,1,2)),
     ('nn_l1_a',dict(loss='l1',h=(256,256,128),epochs=320),(0,1)),
     ('nn_mse_b',dict(loss='mse',h=(512,256),epochs=400,p=0.15),(0,1))]
for nm,kw,seeds in NEW:
    oI=np.zeros(n); oT=np.zeros(n); tI=np.zeros(len(Xe)); tT=np.zeros(len(Xe)); cnt=0
    for tr,va in splits:
        y2=np.c_[yI[tr],yT[tr]]
        vsI=[];vsT=[];tsI=[];tsT=[]
        for s in seeds:
            a,b,c,dd=train_nn(X[tr],y2,X[va],Xe,seed=1000*s+7,**kw)
            vsI.append(a); vsT.append(b); tsI.append(c); tsT.append(dd)
        oI[va]=np.mean(vsI,axis=0); oT[va]=np.mean(vsT,axis=0)
        tI+=np.mean(tsI,axis=0); tT+=np.mean(tsT,axis=0); cnt+=1
    tI/=cnt; tT/=cnt
    mnames.append(nm); PI.append(oI); PT.append(oT); TI.append(tI); TT.append(tT)
    print('  [NN] %-9s iron %.5f time %.5f (%.0fs)'%(nm,wm(yI,oI),wm(yT,oT),time.time()-t0),flush=True)
    np.savez(W+r'\v2_sprint2_src.npz',models=np.array(mnames),PI=np.array(PI),PT=np.array(PT),TI=np.array(TI),TT=np.array(TT),yI=yI,yT=yT)
# 异构GBDT
GB=[('lgbm_extratrees',lambda s: lgb.LGBMRegressor(objective='l1',n_estimators=1200,learning_rate=0.03,num_leaves=31,extra_trees=True,feature_fraction=0.6,bagging_fraction=0.7,verbose=-1,n_jobs=8,random_state=s),(0,1)),
    ('lgbm_topfeat',lambda s: lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,linear_tree=True,feature_fraction=0.5,verbose=-1,n_jobs=8,random_state=s),(0,1))]
for nm,mk,seeds in GB:
    oI=np.zeros(n); oT=np.zeros(n)
    for tr,va in splits:
        oI[va]=np.mean([mk(s).fit(X[tr],yI[tr]).predict(X[va]) for s in seeds],axis=0)
        oT[va]=np.mean([mk(s).fit(X[tr],yT[tr]).predict(X[va]) for s in seeds],axis=0)
    tI=np.mean([mk(s).fit(X,yI).predict(Xe) for s in seeds],axis=0)
    tT=np.mean([mk(s).fit(X,yT).predict(Xe) for s in seeds],axis=0)
    mnames.append(nm); PI.append(oI); PT.append(oT); TI.append(tI); TT.append(tT)
    print('  [GB] %-14s iron %.5f time %.5f (%.0fs)'%(nm,wm(yI,oI),wm(yT,oT),time.time()-t0),flush=True)
    np.savez(W+r'\v2_sprint2_src.npz',models=np.array(mnames),PI=np.array(PI),PT=np.array(PT),TI=np.array(TI),TT=np.array(TT),yI=yI,yT=yT)
PI=np.array(PI); PT=np.array(PT); TI=np.array(TI); TT=np.array(TT)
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
sc=100-50*(wm(yI,sI)+wm(yT,sT))
print('==== L1堆叠(%d模型) OOF: iron %.5f time %.5f -> %.3f 分'%(len(mnames),wm(yI,sI),wm(yT,sT),sc),flush=True)
wI,bI=fit_l1(PI,yI); wT,bT=fit_l1(PT,yT)
print('iron top:',', '.join('%s=%.3f'%(mnames[k],wI[k]) for k in np.argsort(-wI)[:6] if wI[k]>1e-4),flush=True)
print('time top:',', '.join('%s=%.3f'%(mnames[k],wT[k]) for k in np.argsort(-wT)[:6] if wT[k]>1e-4),flush=True)
pI=np.maximum(TI.T@wI+bI,1.0); pT=np.maximum(TT.T@wT+bT,1.0)
out=pd.DataFrame({'sample_id':tpl.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
out.to_csv(TE+r'\result_nn.csv',index=False,encoding='utf-8')
import zipfile
zp=r'D:\AI+钢铁\bf_tap_predict_round2_nn.zip'
if os.path.exists(zp): os.remove(zp)
zz=zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED); zz.write(TE+r'\result_nn.csv','result.csv'); zz.close()
print('已写 result_nn.csv 与 %s'%zp,flush=True)
print('DONE',flush=True)
