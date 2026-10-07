#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
$PY - <<'PYEOF'
import numpy as np, itertools
z=np.load('data/yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
base=[folds['dev%d_base'%f][:,0] for f in range(3)]; yv=[folds['dev%d_y'%f][:,0] for f in range(3)]
inc=[wm(base[f],yv[f]) for f in range(3)]
comp={'F2':[np.load('fttsv_iron_f%d.npy'%f)[:,0] for f in range(3)],
      'F8':[np.load('fttsv8_iron_f%d.npy'%f)[:,0] for f in range(3)],
      'C':[np.load('oof_cat_iron.npy',allow_pickle=True)[f] for f in range(3)],
      'L':[np.load('oof_lgb_iron.npy',allow_pickle=True)[f] for f in range(3)]}
sh={k:[comp[k][f]-(comp[k][f].mean()-base[f].mean()) for f in range(3)] for k in comp}
best=None; rows=[]
for w2,w8,wc,wl in itertools.product(np.arange(0,0.101,0.02),repeat=4):
    tot=w2+w8+wc+wl
    if tot<=0 or tot>0.1201: continue
    g=[]
    for f in range(3):
        p=(1-tot)*base[f]+w2*sh['F2'][f]+w8*sh['F8'][f]+wc*sh['C'][f]+wl*sh['L'][f]
        g.append(inc[f]-wm(p,yv[f]))
    rows.append((min(g),float(np.mean(g)),w2,w8,wc,wl,tot))
rows.sort(reverse=True)
print("== 正确公式: (1-Σw)*inc + Σ w_i*shifted_i ==")
for r in rows[:8]:
    print("  min %+.5f mean %+.5f | w_F2=%.2f w_F8=%.2f w_C=%.2f w_L=%.2f (Σ=%.2f)"%r)
PYEOF