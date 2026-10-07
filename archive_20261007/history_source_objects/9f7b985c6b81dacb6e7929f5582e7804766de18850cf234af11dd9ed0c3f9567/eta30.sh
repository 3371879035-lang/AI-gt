#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
echo "now $(date +%H:%M:%S)"
for f in 0 1 2; do echo "-- OOF$f: $(cat nf_ftt8_$f.log 2>/dev/null | tail -2 | tr '\n' ' ')"; done
ls -l --time-style=+%H:%M:%S fttsv8_*.npy 2>/dev/null
n=$(ls fttsv8_iron_f0.npy fttsv8_iron_f1.npy fttsv8_iron_f2.npy 2>/dev/null | wc -l)
if [ "$n" -ge 3 ]; then
$PY - <<'PYEOF'
import numpy as np
z=np.load('data/yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
base=[folds['dev%d_base'%f][:,0] for f in range(3)]; yv=[folds['dev%d_y'%f][:,0] for f in range(3)]
pr=[np.load('fttsv8_iron_f%d.npy'%f)[:,0] for f in range(3)]
inc=[wm(base[f],yv[f]) for f in range(3)]
print("8-seed FT-Transformer vs incumbent (dev folds): incumbent WMAPE",["%.5f"%x for x in inc])
print("\n w  |   f0      f1      f2    |  min     mean")
for w in (0.05,0.10,0.15,0.20,0.30):
    g=[]
    for f in range(3):
        c=pr[f]-(pr[f].mean()-base[f].mean()); g.append(inc[f]-wm((1-w)*base[f]+w*c,yv[f]))
    print("%.2f | %+.5f %+.5f %+.5f | %+.5f %+.5f"%(w,g[0],g[1],g[2],min(g),np.mean(g)))
PYEOF
fi