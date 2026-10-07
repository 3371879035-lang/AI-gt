# -*- coding: utf-8 -*-
"""用GPT的代码复现 V7A/V8 的 5折OOF (我的折), 再与我们的V9融合寻优"""
import sys, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v8_20260923\code')
from core import read_train, metrics, SEEDS, Anchor, UC, IC, TC
from additive import AdditiveCandidate
from sklearn.model_selection import KFold
DATA=r'D:\AI+钢铁\work\gpt_repo\work\round2_v2_20260922_96.2534\data'
D=read_train(DATA)
y=D[['tap_iron','tap_time_len']].to_numpy(float)
IRON=dict(name='addk_t0_g1_a0.3_p0',target=0,c=.35,gamma=1.,alpha=.3,pair_weight=0.,weight=.5)
TIME=dict(name='addk_t1_g1_a0.03_p0.25',target=1,c=0.,gamma=1.,alpha=.03,pair_weight=.25,weight=.5)
n=len(D); oV7A=np.zeros((n,2)); oV8=np.zeros((n,2)); t0=time.time()
for k,(tr,va) in enumerate(KFold(5,shuffle=True,random_state=0).split(D)):
    dtr=D.iloc[tr].reset_index(drop=True); dva=D.iloc[va].reset_index(drop=True)
    a=Anchor(seeds=SEEDS,historical=False).fit(dtr)
    bva=a.predict_all(dva)
    i=AdditiveCandidate(IRON,a).fit(dtr); t=AdditiveCandidate(TIME,a).fit(dtr)
    p_i=i.predict(dva,base=bva); p_t=t.predict(dva,base=bva)
    oV7A[va]=bva['V7A']
    oV8[va]=np.column_stack([p_i[:,0],p_t[:,1]])
    print('  fold%d %.0fs  V7A %.4f | V8 %.4f'%(k,time.time()-t0,metrics(y[va],oV7A[va])['score'],metrics(y[va],oV8[va])['score']),flush=True)
print()
mV7A=metrics(y,oV7A); mV8=metrics(y,oV8)
print('【GPT V7A】OOF: iron %.5f time %.5f -> %.4f'%(mV7A['wmape_iron'],mV7A['wmape_time'],mV7A['score']))
print('【GPT V8 】OOF: iron %.5f time %.5f -> %.4f'%(mV8['wmape_iron'],mV8['wmape_time'],mV8['score']))
np.savez(r'D:\AI+钢铁\work\v8_oof.npz',oV7A=oV7A,oV8=oV8,y=y)
# 我们的V9 OOF
z=faml=np.load(r'D:\AI+钢铁\work\famlat_tune.npz'); famat=z['c0.35 res0.7 无曲面 ']
zf=np.load(r'D:\AI+钢铁\work\family_oof.npz'); v3t=zf['fT']
from scipy.optimize import linprog
za=np.load(r'D:\AI+钢铁\work\v2_routeA_src.npz',allow_pickle=True); zn=np.load(r'D:\AI+钢铁\work\dreamrsi_new.npz',allow_pickle=True)
PI=np.vstack([za['PI'],zn['PI']]); PT=np.vstack([za['PT'],zn['PT']])
def fit_l1(P,yy):
    k,m=P.shape; cc=np.r_[np.zeros(k+1),np.ones(m)]; Pn=P.T
    A=np.vstack([np.hstack([-Pn,-np.ones((m,1)),-np.eye(m)]),np.hstack([Pn,np.ones((m,1)),-np.eye(m)])])
    r=linprog(cc,A_ub=A,b_ub=np.r_[-yy,yy],bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m,method='highs'); return r.x[:k],r.x[k]
sI=np.zeros(n); sT=np.zeros(n)
for tr,va in KFold(5,shuffle=True,random_state=1).split(D):
    w,b=fit_l1(PI[:,tr],y[tr,0]); sI[va]=PI[:,va].T@w+b
    w,b=fit_l1(PT[:,tr],y[tr,1]); sT[va]=PT[:,va].T@w+b
v9I=0.90*famat+0.10*sI; v9T=v3t
mV9=metrics(y,np.column_stack([v9I,v9T]))
print('【我们V9】OOF: iron %.5f time %.5f -> %.4f'%(mV9['wmape_iron'],mV9['wmape_time'],mV9['score']))
print()
# 全组件融合寻优
def wm1(a,b): return np.abs(a-b).sum()/np.abs(a).sum()
print('=== 融合寻优 (网格) ===')
best=None
for a in np.arange(0,1.001,0.05):      # V8 iron 权重
    for b in np.arange(0,1.001-a+1e-9,0.05):  # V9 iron 权重
        c=1-a-b
        if c<-1e-9: continue
        p=a*oV8[:,0]+b*v9I+c*sI
        v=wm1(y[:,0],p)
        if best is None or v<best[0]: best=(v,a,b,c)
print('  iron: V8 %.2f + V9 %.2f + our_stack %.2f -> %.5f'%(best[1],best[2],best[3],best[0]))
bi=best
best=None
for a in np.arange(0,1.001,0.05):
    for b in np.arange(0,1.001-a+1e-9,0.05):
        c=1-a-b
        if c<-1e-9: continue
        p=a*oV8[:,1]+b*v9T+c*sT
        v=wm1(y[:,1],p)
        if best is None or v<best[0]: best=(v,a,b,c)
print('  time: V8 %.2f + V9 %.2f + our_stack %.2f -> %.5f'%(best[1],best[2],best[3],best[0]))
bt=best
print()
print('==> 最优融合 OOF 分 = %.4f'%(100-50*(bi[0]+bt[0])))
print('    对比: V8 %.4f | V9 %.4f | V7A %.4f'%(mV8['score'],mV9['score'],mV7A['score']))
np.savez(r'D:\AI+钢铁\work\blend_best.npz',bi=np.array(bi[1:]),bt=np.array(bt[1:]),v8=oV8,v9I=v9I,v9T=v9T,sI=sI,sT=sT)
print('DONE',flush=True)
