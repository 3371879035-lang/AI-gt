import sys, numpy as np
sys.path.insert(0, r"Z:\driver")
from pathlib import Path
from scipy.optimize import minimize
import newbase_eval as NE, verified_eval as VE
from _common import load_all
Z = Path("Z:/"); yb = NE.yb
MS, M6, MEM, MDV, PARTS = VE._build(); T2 = NE.T2; bT2 = np.abs(yb-T2).mean()
X, names, Y, pt, cov, folds, N = load_all()
cols=[]; names_=[]
def fa_from(root, name, seed):
    d={}
    for f in ("dev0","dev1","dev2"):
        p=Z/root/"pool"/("%s__%d__%s.npz"%(name,seed,f))
        if not p.exists(): return None
        with np.load(p) as z: d[f]=z["time"]
    return NE.fa(d)
for s in [260927,260940,260941,260942,260943,260944,260945,260946,260947,260948,260949,260950,260951,260952,260953,260954,260955]+[320001+i for i in range(12)]:
    r=fa_from("research/newpool2","d16",s)
    if r is not None: cols.append(r); names_.append("d%d"%s)
for s in [340001,340002,340003]+[340021+i for i in range(9)]+[340051+i for i in range(12)]+[340063+i for i in range(12)]:
    r=fa_from("research/cfgpool","c8",s)
    if r is not None: cols.append(r); names_.append("c8_%d"%s)
for i in range(1,49):
    r=fa_from("research/rndpool","t%04d"%i,350000+i)
    if r is not None: cols.append(r); names_.append("t%d"%i)
for i in range(1,17):
    r=fa_from("research/rndpool","r%04d"%i,350000+i)
    if r is not None: cols.append(r); names_.append("r%d"%i)
for n,s in (("v_ep500",270005),("m0017",280017),("m0037",280037),("m0025",280025),("m0008",280008),("m0013",280013),("m0051",280051)):
    root="research/newpool3" if n=="v_ep500" else "research/newpool4"
    r=fa_from(root,n,s)
    if r is not None: cols.append(r); names_.append(n)
for i in (1,2,3,4,5,6):
    arr=np.full(N,np.nan)
    if i==1:
        for f in ("dev0","dev1","dev2"):
            zz=np.load(Z/"research/v20y_retrain/folds"/("fold_%s.npz"%f)); arr[zz["va"]]=zz["e"][:,1]
    else:
        for f in ("dev0","dev1","dev2"):
            zz=np.load(Z/"research/v20ypool"/("v%d__%s.npz"%(i,f))); arr[zz["va"]]=zz["e"][:,1]
    cols.append(arr[VE.SUB]); names_.append("v18_%d"%i)
# NEW: 29 shipped kit members
for j in range(MEM.shape[0]):
    cols.append(MEM[j]); names_.append("kit_%02d"%j)
A=np.stack(cols,1); print("models:", A.shape)
p=A.shape[1]
def f(w): return np.abs(yb-A@w).mean()
r=minimize(f, np.full(p,1.0/p), method="SLSQP", bounds=[(0,1)]*p, constraints=({"type":"eq","fun":lambda w:w.sum()-1},), options={"maxiter":200,"ftol":1e-8})
w=np.maximum(r.x,0); w=w/w.sum(); base=A@w
print("stack2 base MAE %.4f | nonzero %d" % (np.abs(yb-base).mean(), int((w>1e-4).sum())))
top=np.argsort(-w)[:12]
for i in top: print("   %-10s %.3f" % (names_[i], w[i]))
out={}
for lam in (1.0,1.25,1.5):
    q=T2+lam*(base-T2); q=q-(q.mean()-T2.mean())
    d=np.abs(yb-q).mean()-bT2
    nn=sum(1 for _,va,_ in PARTS if np.abs(yb[va]-q[va]).mean()<np.abs(yb[va]-T2[va]).mean())
    mx=max(abs(float(np.mean(q[va]-T2[va]))) for _,va,_ in PARTS)
    out[lam]=(float(d),nn,float(mx))
    print("stack2 lam=%.2f dMAE %+.5f gain@.045 %+.5f neg %d/30 maxshift %.4f"%(lam,d,0.045*(-d),nn,mx))
np.savez_compressed(Z/"research/stack2_weights.npz", w=w, names=np.array(names_))