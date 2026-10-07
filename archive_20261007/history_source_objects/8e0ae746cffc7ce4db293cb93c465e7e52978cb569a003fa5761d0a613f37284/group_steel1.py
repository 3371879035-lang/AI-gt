import numpy as np
from pathlib import Path
root=Path(r'D:\AI+钢铁1'); ds=np.load(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\dataset.npz',allow_pickle=True); y=ds['y'].astype(float); pr=Path(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\parents_w07')
from collections import defaultdict
G=defaultdict(dict)
for p in root.rglob('prediction.npz'):
 try:
  z=np.load(p,allow_pickle=True); idx=z['valid'].astype(int); pred=z['raw'].astype(float)
  if pred.ndim!=2 or pred.shape[1]!=2: continue
  fold=None; par=None
  for f in ('dev0','dev1','dev2'):
   q=np.load(pr/f/'predictions.npz',allow_pickle=True)
   if np.array_equal(idx,q['valid_idx']): fold=f; par=q['valid_pred'].astype(float);break
  if fold is None: continue
  tr=y[idx]; w=lambda a:np.abs(a-tr).sum(0)/np.abs(tr).sum(0); g=w(par)-w(pred)
  # use immediate job name and also stage/experiment path labels
  name=p.parent.name
  G[name][fold]=g
 except: pass
out=[]
for name,d in G.items():
 if len(d)<3: continue
 arr=np.array([d[f] for f in ('dev0','dev1','dev2')]); out.append((arr[:,0].mean(),arr[:,1].mean(),sum((arr>0).all(1)),name,arr.tolist()))
for x in sorted(out,key=lambda t:t[0]+t[1],reverse=True)[:100]: print(x)
print('groups',len(out))
