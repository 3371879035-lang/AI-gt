#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
echo "now $(date +%H:%M:%S)"
for f in 0 1 2; do echo "-- L OOF$f: $(cat nf_fttL_$f.log 2>/dev/null | tail -2 | tr '\n' ' ')"; done
for i in 0 1 2 3; do echo "-- L shard$i: $(tail -1 nf_fttLfull_$i.log 2>/dev/null)"; done
ls -l --time-style=+%H:%M:%S fttsL_*.npy fttL_shard*.npy 2>/dev/null
echo "procs: OOF=$(pgrep -fc 'fttL.py fttsv') shards=$(pgrep -fc fttL_full.py)"
n=$(ls fttsL_iron_f0.npy fttsL_iron_f1.npy fttsL_iron_f2.npy 2>/dev/null | wc -l)
if [ "$n" -ge 3 ]; then
$PY - <<'PYEOF'
import numpy as np
z=np.load('data/yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
base=[folds['dev%d_base'%f][:,0] for f in range(3)]; yv=[folds['dev%d_y'%f][:,0] for f in range(3)]
inc=[wm(base[f],yv[f]) for f in range(3)]
pr=[np.load('fttsL_iron_f%d.npy'%f)[:,0] for f in range(3)]
print("== FT-L (d96/l4/450ep/8seed) iron ==")
print("\n w  |   f0      f1      f2    |  min     mean")
for w in (0.02,0.04,0.06,0.08,0.10):
    g=[]
    for f in range(3):
        c=pr[f]-(pr[f].mean()-base[f].mean()); g.append(inc[f]-wm((1-w)*base[f]+w*c,yv[f]))
    print("%.2f | %+.5f %+.5f %+.5f | %+.5f %+.5f"%(w,g[0],g[1],g[2],min(g),np.mean(g)))
# 与既有家族组合
F2=[np.load('fttsv_iron_f%d.npy'%f)[:,0] for f in range(3)]
F8=[np.load('fttsv8_iron_f%d.npy'%f)[:,0] for f in range(3)]
sh=lambda p,f: p-(p.mean()-base[f].mean())
import itertools
print("\n== 4家族网格 top6 (F2,F8,FL) ==")
rows=[]
for w2,w8,wl in itertools.product(np.arange(0,0.101,0.02),repeat=3):
    tot=w2+w8+wl
    if tot<=0 or tot>0.1201: continue
    g=[inc[f]-wm((1-tot)*base[f]+w2*sh(F2[f],f)+w8*sh(F8[f],f)+wl*sh(pr[f],f),yv[f]) for f in range(3)]
    rows.append((min(g),float(np.mean(g)),w2,w8,wl,tot))
rows.sort(reverse=True)
for r in rows[:6]: print("  min %+.5f mean %+.5f | w_F2=%.2f w_F8=%.2f w_FL=%.2f (tot %.2f)"%r)
PYEOF
fi