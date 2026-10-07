import numpy as np
from pathlib import Path
root=Path(r'D:\AI+钢铁2\research\20261001_until20\artifacts')
rows=[]
for p in root.rglob('*.npz'):
 try:
  z=np.load(p,allow_pickle=True)
  if not all(k in z for k in ('pred','truth','parent','valid_idx')): continue
  pred=z['pred'].astype(float); truth=z['truth'].astype(float); par=z['parent'].astype(float)
  w=lambda a: np.abs(a-truth).sum(0)/np.abs(truth).sum(0)
  g=w(par)-w(pred)
  rows.append((p.parent.name,p,g))
 except: pass
for name,p,g in rows:
 if (g>0).any(): print(name, p.name, 'iron',g[0],'time',g[1])
