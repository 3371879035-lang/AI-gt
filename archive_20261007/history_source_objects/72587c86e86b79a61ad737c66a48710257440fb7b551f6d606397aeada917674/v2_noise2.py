# -*- coding: utf-8 -*-
"""用"异质模型残差协方差"估计不可消除噪声 -> 推算理论极限"""
import numpy as np, pandas as pd, warnings, itertools
warnings.filterwarnings('ignore')
W=r'D:\AI+钢铁\work'
z=np.load(W+r'\v2_routeA_src.npz',allow_pickle=True)
m=list(z['models']); PI=z['PI']; PT=z['PT']; yI=z['yI']; yT=z['yT']
print('='*86); print('噪声底估计: sigma_n = sqrt(corr(e1,e2)*sd(e1)*sd(e2))  (要求两模型足够"异质")')
print('='*86)
pairs=[('cat5_bag','mlp'),('cat6','mlp') if 'cat6' in m else ('catbest','mlp'),('cat5_bag','lgbm_lt_log_bag'),
       ('cat_log','mlp'),('cat5_bag','nn_mse_a') if 'nn_mse_a' in m else ('cat5_bag','poly2_id'),
       ('mlp','lgbm_lt'),('catbest','poly2') if 'poly2' in m else ('cat','poly2_id')]
est={}
for tgt,P,y in [('iron',PI,yI),('time',PT,yT)]:
    print('\n--- %s (标签std %.2f, 我们最好模型残差std %.2f) ---'%(tgt,y.std(),(y-P[m.index(x) ] if False else 0) if False else 0))
    rows=[]
    for a,b in pairs:
        if a not in m or b not in m: continue
        e1=y-P[m.index(a)]; e2=y-P[m.index(b)]
        rho=np.corrcoef(e1,e2)[0,1]
        sn=np.sqrt(max(rho,0)*e1.std()*e2.std())
        rows.append((a,b,rho,e1.std(),e2.std(),sn))
        print('   %-16s vs %-16s  rho=%.3f  sd=%.2f/%.2f  ->  sigma_n=%.2f'%(a,b,rho,e1.std(),e2.std(),sn))
    if rows:
        sns=np.array([r[5] for r in rows]); est[tgt]=np.median(sns)
        print('   ===> %s 噪声std 估计中位数 %.2f'%(tgt,np.median(sns)))
print()
print('='*86); print('理论极限推算')
print('='*86)
sI=est.get('iron'); sT=est.get('time')
mi=sI*np.sqrt(2/np.pi)/yI.mean(); mt=sT*np.sqrt(2/np.pi)/yT.mean()
print('  sigma_iron=%.2f -> 理论最优归一化MAE=%.5f'%(sI,mi))
print('  sigma_time=%.2f -> 理论最优归一化MAE=%.5f'%(sT,mt))
print('  => 理论最高分 ≈ %.2f'%(100-50*(mi+mt)))
print()
print('  对照: 我们 OOF 96.01 / 实测 96.0663 | ChatGPT 96.2534 | 榜首 96.3610')
