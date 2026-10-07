import numpy as np, csv, sys, json
sys.path.insert(0, r"Z:\driver")
from _common import load_all, REPO
from pathlib import Path
Z=Path("Z:/"); R=Z/"repro_repo"
X,names,Y,parent_t,cover,folds,n=load_all()
print("fold keys:", {f:sorted(list(folds[f].keys())) for f in folds})
for f in folds: 
    tr=np.asarray(folds[f]["train"]); va=np.asarray(folds[f]["valid"]); print(" ", f, "train",len(tr),"valid",len(va),"overlap",len(np.intersect1d(tr,va)))
z=np.load(R/"work/agent_dream_20260927_v4/evidence/r19b/dev0/MATCHED.npz")
print("MATCHED keys:", z.files, [z[k].shape for k in z.files])
# spout_no
rows=list(csv.DictReader(open(REPO/"work/v20y_final_20260926/data/train_samples.csv",encoding="utf-8-sig")))
print("row keys:", list(rows[0].keys()))
sp=np.array([int(r["spout_no"]) for r in rows])
print("spout_no: %d unique, counts %s" % (len(np.unique(sp)), np.bincount(sp)[:12]))
# dev2 path
d2=R/"work/structural_dream_20260927_r11_logsmooth/runs/dev2"
print("dev2 dir:", d2.exists(), sorted([p.name for p in d2.iterdir()])[:12] if d2.exists() else None)
