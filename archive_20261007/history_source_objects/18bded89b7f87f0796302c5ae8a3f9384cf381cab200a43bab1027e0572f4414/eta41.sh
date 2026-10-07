#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
date +%H:%M:%S
for f in 0 1 2; do echo "-- L OOF$f: $(cat nf_fttL_$f.log 2>/dev/null | tail -1)"; done
ls fttsL_iron_f*.npy 2>/dev/null | wc -l
n=$(ls fttsL_iron_f?.npy 2>/dev/null | wc -l)
if [ "$n" -ge 3 ]; then
$PY - <<'PYEOF'
import numpy as np, itertools
z=np.load('data/yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
base=[folds['dev%d_base'%f][:,0] for f in range(3)]; yv=[folds['dev%d_y'%f][:,0] for f in range(3)]
inc=[wm(base[f],yv[f]) for f in range(3)]
FL=[np.load('fttsL_iron_f%d.npy'%f)[:,0] for f in range(3)]
F2=[np.load('fttsv_iron_f%d.npy'%f)[:,0] for f in range(3)]
F8=[np.load('fttsv8_iron_f%d.npy'%f)[:,0] for f in range(3)]
sh=lambda p,f: p-(p.mean()-base[f].mean())
for nm,v in (('FL',FL),('F2',F2),('F8',F8)):
    best=max((min(inc[f]-wm((1-w)*base[f]+w*sh(v[f],f),yv[f]) for f in range(3)),
              float(np.mean([inc[f]-wm((1-w)*base[f]+w*sh(v[f],f),yv[f]) for f in range(3)])),w) for w in (0.02,0.04,0.06,0.08,0.10))
    print("SINGLE %s min %+.5f mean %+.5f w=%.2f"%(nm,best[0],best[1],best[2]))
rows=[]
for w2,w8,wl in itertools.product(np.arange(0,0.121,0.02),repeat=3):
    tot=w2+w8+wl
    if tot<=0 or tot>0.1201: continue
    g=[inc[f]-wm((1-tot)*base[f]+w2*sh(F2[f],f)+w8*sh(F8[f],f)+wl*sh(FL[f],f),yv[f]) for f in range(3)]
    rows.append((min(g),float(np.mean(g)),w2,w8,wl,tot))
rows.sort(reverse=True)
for r in rows[:5]: print("GRID min %+.5f mean %+.5f wF2=%.2f wF8=%.2f wFL=%.2f"%(r[0],r[1],r[2],r[3],r[4]))
PYEOF
else
echo "FT-L OOF not done yet: $(pgrep -fc 'fttL.py fttsv') procs"
fi