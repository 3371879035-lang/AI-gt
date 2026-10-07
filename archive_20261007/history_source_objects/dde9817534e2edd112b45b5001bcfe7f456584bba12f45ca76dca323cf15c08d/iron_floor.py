import numpy as np, sys
sys.path.insert(0, r"Z:\driver")
from _common import load_all
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
Z=Path("Z:/"); R=Z/"repro_repo"
X,names,Y,parent_t,cover,folds,n=load_all()
print("features (%d): %s" % (len(names), ", ".join(names)))
print("X nan count:", int(np.isnan(X).sum()))
Xm = np.nanmedian(X, axis=0); Xu = np.where(np.isnan(X), Xm, X)
sd = Xu.std(0); sd[sd==0]=1.0; Xs = (Xu-Xu.mean(0))/sd
nn = NearestNeighbors(n_neighbors=11).fit(Xs)
dist, idx = nn.kneighbors(Xs)
for j,tgt in enumerate(("iron","time")):
    y = Y[:,j]
    print("\n--- %s : mean|y|=%.2f ---" % (tgt, np.abs(y).mean()))
    # E|dy| binned by distance, extrapolate to 0
    rows=[]
    for k in range(1,11):
        d = dist[:,k]; dy = np.abs(y[idx[:,k]]-y)
        rows.append((k, d.mean(), dy.mean()))
    rows=np.array(rows)
    A=np.vstack([rows[:,1], np.ones(len(rows))]).T
    coef,*_=np.linalg.lstsq(A, rows[:,2], rcond=None)
    print("  k : mean_dist  E|dy|")
    for k,md,ed in rows: print("   %2d  %6.3f  %8.3f" % (k, md, ed))
    print("  extrapolated E|dy| at dist->0 : %.3f  => sigma ~ %.3f  => median-MAE floor ~ %.3f" % (coef[1], coef[1]/1.1284, 0.7979*coef[1]/1.1284))
    md = dist[:,1]; dy=np.abs(y[idx[:,1]]-y)
    sel = md < np.percentile(md, 20)
    print("  closest-20%% pairs: mean dist %.3f, E|dy| %.3f -> floor %.3f" % (md[sel].mean(), dy[sel].mean(), 0.7071*dy[sel].mean()))
    print("  parent MAE on dev folds:", end=" ")
    for f in ("dev0","dev1"):
        va=np.asarray(folds[f]["valid"]); ref=np.load(R/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))["baseline"][:,j]
        print("%s %.3f" % (f, np.abs(ref-y[va]).mean()), end="  ")
    print()
