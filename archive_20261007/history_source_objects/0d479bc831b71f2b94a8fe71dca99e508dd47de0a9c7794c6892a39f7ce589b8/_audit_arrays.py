import numpy as np, json
from pathlib import Path
r=Path(r'''D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-AI+钢铁-张一涵\AIC-2026-53177580-模型文件\time''')
with np.load(r/'experts_full_time.npz') as z:
 print(z.files,{k:z[k].shape for k in z.files},{k:str(z[k].dtype) for k in z.files})
a=[]
for p in sorted((r/'poolT').glob('t_*.npy')):
 a.append(np.load(p))
print('poolT',len(a), {x.shape for x in a}, {x.dtype for x in a},all(np.isfinite(x).all() and (x>0).all() for x in a))
