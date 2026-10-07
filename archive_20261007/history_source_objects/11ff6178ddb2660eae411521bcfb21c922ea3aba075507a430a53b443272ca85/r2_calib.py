# -*- coding: utf-8 -*-
"""校准: 真实(初赛)数据上 模型R2 -> 分数增益 的换算关系"""
import numpy as np, pandas as pd, sys, lightgbm as lgb
sys.path.insert(0,r'D:\AI+钢铁\work')
from baseline_v1 import load, wmape
from ablation import build_feats
tr,ta,tb,tc,op,bc,hi=load()
cut=pd.Timestamp('2024-10-01')
trn=tr[tr.reference_time<cut].reset_index(drop=True); val=tr[tr.reference_time>=cut].reset_index(drop=True)
Xtr=build_feats(trn,trn,op,bc,['time','op','bc','lag','level']); Xva=build_feats(trn,val,op,bc,['time','op','bc','lag','level'])
y=trn[['tap_iron','tap_time_len']]; yv=val[['tap_iron','tap_time_len']]
res={}
for tgt in ['tap_iron','tap_time_len']:
    m=lgb.LGBMRegressor(objective='mae',n_estimators=500,learning_rate=0.03,num_leaves=15,min_child_samples=30,
                        subsample=0.8,colsample_bytree=0.6,reg_lambda=1.0,verbose=-1,random_state=42).fit(Xtr,y[tgt])
    p=m.predict(Xva); res[tgt]=p
def r2(a,p): return 1-((a-p)**2).sum()/((a-a.mean())**2).sum()
wi0=wmape(yv.tap_iron.values,np.full(len(yv),trn.tap_iron.mean())); wi=wmape(yv.tap_iron.values,res['tap_iron'])
wt0=wmape(yv.tap_time_len.values,np.full(len(yv),trn.tap_time_len.mean())); wt=wmape(yv.tap_time_len.values,res['tap_time_len'])
print('初赛真实数据(时间顺序验证集 Oct-Nov):')
print('  tap_iron : 模型 R2=%+.4f  WMAPE %.4f -> %.4f (改善 %.4f)'%(r2(yv.tap_iron.values,res['tap_iron']),wi0,wi,wi0-wi))
print('  tap_time : 模型 R2=%+.4f  WMAPE %.4f -> %.4f (改善 %.4f)'%(r2(yv.tap_time_len.values,res['tap_time_len']),wt0,wt,wt0-wt))
print('  => 综合分增益 = %.2f 分'%(100*0.5*((wi0-wi)+(wt0-wt))))
print()
print('复赛合成数据上可检出的信号上限约 R2<=0.01, 按上面换算比例:')
print('  R2=0.01 -> 期望增益约 %.2f~%.2f 分 (粗略线性外推)'%(100*0.5*(wi0-wi)*(0.01/0.05),100*0.5*(wt0-wt)*(0.01/0.05)))
