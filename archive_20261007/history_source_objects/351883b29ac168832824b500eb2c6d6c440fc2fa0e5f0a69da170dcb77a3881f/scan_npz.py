import numpy as np
from pathlib import Path
root=Path(r'D:\AI+钢铁2\research\20261001_until20\artifacts')
rows=[]
for p in root.rglob('*.npz'):
 try:
  z=np.load(p,allow_pickle=True)
  ks=list(z.files); shapes={k:tuple(z[k].shape) for k in ks}
  if any('pred' in k for k in ks): rows.append((str(p),ks,shapes))
 except Exception as e: pass
print('count',len(rows))
for r in rows[:180]: print(r)
