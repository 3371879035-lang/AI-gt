#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
$PY - <<'PYEOF'
import numpy as np
z=np.load('data/yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
WS=(0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50)
base=[folds['dev%d_base'%f][:,0] for f in range(3)]
yv=[folds['dev%d_y'%f][:,0] for f in range(3)]
pr=[np.load('fttsv_iron_f%d.npy'%f)[:,0] for f in range(3)]
inc_w=[wm(base[f],yv[f]) for f in range(3)]
print("incumbent dev WMAPE per fold:", ["%.5f"%x for x in inc_w])
print("\n w |  f0      f1      f2     | min     mean")
for w in WS:
    g=[]
    for f in range(3):
        c=pr[f]-(pr[f].mean()-base[f].mean())
        g.append(inc_w[f]-wm((1-w)*base[f]+w*c,yv[f]))
    print("%.2f| %+.5f %+.5f %+.5f | %+.5f %+.5f"%(w,g[0],g[1],g[2],min(g),np.mean(g)))
PYEOF