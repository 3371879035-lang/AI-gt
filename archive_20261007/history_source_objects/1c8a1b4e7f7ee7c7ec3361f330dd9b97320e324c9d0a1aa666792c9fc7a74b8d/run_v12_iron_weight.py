from __future__ import annotations
# Exploratory fresh-audit script. This file records the frozen comparison only;
# it did not finish the expensive anchor-building stage, so there are no V12 metrics.
import sys,json,concurrent.futures
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]/'parallel_rsi_v9_20260923'
sys.path.insert(0,str(ROOT/'code'))
from core import read_train,metrics,TC,UC
from v9_kernels import FlexibleAdditiveKRR

def work(stage,fold):
    fd=ROOT/'results'/stage/f'fold{fold}'
    D=read_train(ROOT/'data')
    a=np.load(fd/'anchors.npz')
    tr=D.iloc[a['tr']];va=D.iloc[a['va']]
    base={k:a[k] for k in ['V3','V6','V7A']};y=a['y'];ref=metrics(y,base['V7A'])['score']
    mt=FlexibleAdditiveKRR('rbf',1.0,.03,pair=(TC.index('coal_rate'),TC.index('all_quality')),pair_weight=.25).fit(
        tr[TC].to_numpy(float),np.log(tr.tap_time_len.to_numpy(float)))
    traw=np.exp(mt.predict(va[TC].to_numpy(float)));tp=.25*base['V7A'][:,1]+.75*traw
    raws=[]
    for c in [.35,.50]:
        z=np.log(tr.tap_iron.to_numpy(float))-c*np.log(tr.tap_time_len.to_numpy(float))
        m=FlexibleAdditiveKRR('rbf',1.0,.3).fit(tr[UC].to_numpy(float),z)
        raws.append(np.exp(m.predict(va[UC].to_numpy(float))+c*np.log(tp)))
    fam=np.sqrt(raws[0]*raws[1])
    rows=[]
    for w in [.50,.65]:
        pred=np.c_[(1-w)*base['V7A'][:,0]+w*fam,tp]
        info=metrics(y,pred)
        rows.append(dict(fold=fold,weight=w,gain=info['score']-ref,**info))
    return rows
