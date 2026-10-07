import numpy as np
from pathlib import Path
root=Path(r'D:\AI+钢铁1')
ds=np.load(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\dataset.npz',allow_pickle=True); y=ds['y'].astype(float)
parent_root=Path(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\parents_w07')
rows=[]
for p in root.rglob('prediction.npz'):
 try:
  z=np.load(p,allow_pickle=True)
  if not all(k in z for k in ('valid','raw')): continue
  idx=z['valid'].astype(int); pred=z['raw'].astype(float)
  if len(idx)!=len(pred) or pred.ndim!=2 or pred.shape[1]!=2: continue
  # only canonical folds by exact size and valid-index matching
  fold=None
  for f in ('dev0','dev1','dev2'):
   q=np.load(parent_root/f/'predictions.npz',allow_pickle=True)
   if np.array_equal(idx,q['valid_idx']): fold=f; parent=q['valid_pred'].astype(float); break
  if fold is None: continue
  truth=y[idx]
  w=lambda a: np.abs(a-truth).sum(0)/np.abs(truth).sum(0)
  g=w(parent)-w(pred)
  rows.append((str(p),fold,g,float(100-50*w(pred).sum()),float(np.mean(abs(pred-parent)))))
 except Exception as e: pass
print('matched',len(rows))
for p,f,g,s,d in sorted(rows,key=lambda x:-(x[2].sum()))[:160]:
 if (g>0).any() or g.sum()>0: print(f,Path(p).parent.name,'gi',round(float(g[0]),7),'gt',round(float(g[1]),7),'sum',round(float(g.sum()),7),'score',round(s,5),'meanabs',round(d,4),p)
