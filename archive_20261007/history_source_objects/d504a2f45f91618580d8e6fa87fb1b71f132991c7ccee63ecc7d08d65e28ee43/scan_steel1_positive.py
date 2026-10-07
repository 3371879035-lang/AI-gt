import numpy as np
from pathlib import Path
root=Path(r'D:\AI+钢铁1')
rows=[]
for p in root.rglob('*.npz'):
 try:
  z=np.load(p,allow_pickle=True)
  if not all(k in z for k in ('pred','truth','parent')): continue
  pred=z['pred'].astype(float); truth=z['truth'].astype(float); par=z['parent'].astype(float)
  if pred.ndim!=2 or pred.shape[1]!=2: continue
  w=lambda a: np.abs(a-truth).sum(0)/np.abs(truth).sum(0)
  g=w(par)-w(pred)
  rows.append((str(p),g))
 except: pass
print('files',len(rows))
for p,g in rows:
 if (g>0).any(): print(Path(p).parent.name,Path(p).parent.parent.name,'gi',float(g[0]),'gt',float(g[1]),p)
