import numpy as np
from pathlib import Path
root=Path(r'D:\AI+钢铁2\research\20261003_until11\artifacts')
rows=[]
for p in root.rglob('*.npz'):
 try:
  z=np.load(p,allow_pickle=True)
  ks=set(z.files)
  if not {'pred','truth','parent'}.issubset(ks): continue
  pred=z['pred'].astype(float); truth=z['truth'].astype(float); par=z['parent'].astype(float)
  w=lambda a: np.abs(a-truth).sum(0)/np.abs(truth).sum(0)
  g=w(par)-w(pred)
  rows.append((p.parent.name,p.name,g))
 except Exception as e: pass
print('files',len(rows))
for name,file,g in rows:
 if (g>0).any(): print(name,file,'gi',g[0],'gt',g[1])
