"""resid_screen: is the OOF residual of the retrained base learnable?
base(r) = OOF prediction of wide29 (0.6*M29 + 0.4*V7, each row predicted by the model that did not see it).
For each of the 30 partitions: fit CatBoost(MAE) on train residuals, evaluate base+resid on val."""
import sys, numpy as np
sys.path.insert(0, r"Z:\driver")
import newbase_eval as NE, verified_eval as VE
from _common import load_all
Z = __import__("pathlib").Path("Z:/")
X, names, Y, pt, cover, folds, n = load_all()
y = Y[:, 1]; SUB = VE.SUB; yb = NE.yb
def row(root, name, seed):
    d = {}
    for f in ("dev0","dev1","dev2"):
        with np.load(Z/root/"pool"/("%s__%d__%s.npz" % (name, seed, f))) as z: d[f] = z["time"]
    return NE.fa(d)
seeds = [260927,260940,260941,260942,260943,260944,260945,260946,260947,260948,260949,260950,260951,260952,260953,260954,260955]+[320001+i for i in range(12)]
M29 = np.mean([row("research/newpool2","d16",s) for s in seeds],0)
V7 = np.mean([row("research/newpool3","v_ep500",270005)]+[row("research/newpool4",nm,sd) for nm,sd in (("m0017",280017),("m0037",280037),("m0025",280025),("m0008",280008),("m0013",280013),("m0051",280051))],0)
BASE = 0.6*M29+0.4*V7
resid = yb - BASE
print("base MAE %.4f | resid mean %+.4f std %.4f" % (np.abs(resid).mean(), resid.mean(), resid.std()))
from catboost import CatBoostRegressor
deltas = []; base_maes=[]; T2_maes=[]
MS_,M6_,MEM_,MDV_,PARTS_ = VE._build()
for i,(bucket,va,tr) in enumerate(PARTS_):
    m = CatBoostRegressor(iterations=900, depth=4, learning_rate=0.04, l2_leaf_reg=20, loss_function="MAE",
                          random_seed=500+i, thread_count=1, verbose=False, allow_writing_files=False)
    m.fit(X[SUB][tr], resid[tr])
    p = BASE[va] + m.predict(X[SUB][va])
    deltas.append(float(np.abs(yb[va]-p).mean() - np.abs(yb[va]-BASE[va]).mean()))
    base_maes.append(float(np.abs(yb[va]-BASE[va]).mean()))
    T2_maes.append(float(np.abs(yb[va]-NE.T2[va]).mean()))
    if i % 5 == 4: print("  %d/30 mean delta so far %+.5f" % (i+1, np.mean(deltas)), flush=True)
print("RESULT: mean delta vs base %+.5f (neg = better) | base %.4f | T2 %.4f" % (np.mean(deltas), np.mean(base_maes), np.mean(T2_maes)))
print("folds improved: %d/30" % sum(1 for d in deltas if d < 0))