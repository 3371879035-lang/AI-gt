# -*- coding: utf-8 -*-
"""V2: PyTorch MLP (多seed平均) 5折CV"""
import numpy as np, pandas as pd, warnings, time, torch, torch.nn as nn
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
TR=r'D:\AI+钢铁\复赛_train'
torch.set_num_threads(4)
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(np.float32); yI=d.tap_iron.values.astype(np.float32); yT=d.tap_time_len.values.astype(np.float32)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def mknet(dim):
    return nn.Sequential(nn.Linear(dim,512),nn.GELU(),nn.Dropout(0.1),nn.Linear(512,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,128),nn.GELU(),nn.Linear(128,1))
def fit_pred(Xtr,ytr,Xva,seed,epochs=250,lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    sc=StandardScaler().fit(Xtr); A=torch.tensor(sc.transform(Xtr),dtype=torch.float32); B=torch.tensor(sc.transform(Xva),dtype=torch.float32)
    mu,sd=ytr.mean(),ytr.std(); ya=torch.tensor((ytr-mu)/sd,dtype=torch.float32).view(-1,1)
    net=mknet(A.shape[1]); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    lossf=nn.L1Loss(); n=len(A); bs=256
    for ep in range(epochs):
        net.train(); perm=torch.randperm(n)
        for i in range(0,n,bs):
            idx=perm[i:i+bs]; opt.zero_grad(); l=lossf(net(A[idx]),ya[idx]); l.backward(); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad(): return (net(B).view(-1).numpy()*sd+mu)
kf=list(KFold(5,shuffle=True,random_state=0).split(X))
for nm,yv in [('iron',yI),('time',yT)]:
    t0=time.time(); oof=np.zeros(len(X))
    for f,(tr,va) in enumerate(kf):
        ps=[fit_pred(X[tr],yv[tr],X[va],seed=1000*s+7) for s in range(3)]
        oof[va]=np.mean(ps,axis=0)
        print('   [%s] fold%d done %.0fs WMAPE(fold)=%.5f'%(nm,f,time.time()-t0,wm(yv[va],oof[va])),flush=True)
    print('  == MLP %s: OOF WMAPE %.5f  R2 %.4f'%(nm,wm(yv,oof),r2_score(yv,oof)),flush=True)
print('DONE',flush=True)
