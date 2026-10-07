import numpy as np, sys, json
sys.path.insert(0, r"Z:\driver")
from _common import load_all
from pathlib import Path
Z=Path("Z:/"); R=Z/"repro_repo"
X,names,Y,parent_t,cover,folds,n = load_all()
y_iron, y_time = Y[:,0], Y[:,1]
print("train n=%d  iron mean|y|=%.2f  time mean|y|=%.2f" % (n, np.abs(y_iron).mean(), np.abs(y_time).mean()))
print("iron label: min %.1f p05 %.1f median %.1f p95 %.1f max %.1f" % (y_iron.min(), np.percentile(y_iron,5), np.median(y_iron), np.percentile(y_iron,95), y_iron.max()))
for f in ("dev0","dev1"):
    base = R/"work/agent_dream_20260927_v4/evidence/r19b"/f
    va = np.asarray(folds[f]["valid"]); tr = np.asarray(folds[f]["train"]) if "train" in folds[f] else np.setdiff1d(np.arange(n), va)
    ref = np.load(base/"MATCHED.npz")["baseline"][:,0]
    e1 = np.load(base/"jobs/champion_expert_260927/prediction.npz")["raw"][:,0]
    e2 = np.load(base/"jobs/champion_expert_260928/prediction.npz")["raw"][:,0]
    mdv = 2.0*ref - 0.5*(e1+e2)
    yi = y_iron[va]
    for nm,p in (("ref(baseline)",ref),("mdv_iron",mdv),("exp1",e1),("exp2",e2),("mean2",0.5*(e1+e2))):
        print("  %-14s %s: MAE %.4f  WMAPE %.6f  bias %+0.3f" % (nm, f, np.abs(p-yi).mean(), np.abs(p-yi).sum()/np.abs(yi).sum(), (p-yi).mean()))
    # constant baselines
    for nm,p in (("const median(tr)",np.full(len(va), np.median(y_iron[tr]))),("const mean(tr)",np.full(len(va), y_iron[tr].mean()))):
        print("  %-14s %s: MAE %.4f  WMAPE %.6f" % (nm, f, np.abs(p-yi).mean(), np.abs(p-yi).sum()/np.abs(yi).sum()))
