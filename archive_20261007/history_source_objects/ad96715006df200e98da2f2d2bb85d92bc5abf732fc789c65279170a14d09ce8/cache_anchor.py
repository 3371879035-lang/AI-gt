# -*- coding: utf-8 -*-
"""缓存 Anchor 逐折预测(只需算一次), 供后续大量核超参搜索复用"""
import sys, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, SEEDS, Anchor
from sklearn.model_selection import KFold
DATA=r'D:\AI+钢铁\work\gpt_repo\work\round2_v2_20260922_96.2534\data'
D=read_train(DATA); y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
out={}
t0=time.time()
for seed in [0,99]:
    folds=list(KFold(5,shuffle=True,random_state=seed).split(D))
    for k,(tr,va) in enumerate(folds):
        a=Anchor(seeds=SEEDS,historical=False).fit(D.iloc[tr].reset_index(drop=True))
        bva=a.predict_all(D.iloc[va].reset_index(drop=True))
        out['s%d_f%d_tr'%(seed,k)]=tr; out['s%d_f%d_va'%(seed,k)]=va
        out['s%d_f%d_V7A'%(seed,k)]=bva['V7A']
        print('  seed%d fold%d  V7A %.4f  (%.0fs)'%(seed,k,metrics(y[va],bva['V7A'])['score'],time.time()-t0),flush=True)
np.savez(r'D:\AI+钢铁\work\anchor_cache.npz',**out)
print('已缓存:',len(out),'个数组  用时 %.0fs'%(time.time()-t0))
