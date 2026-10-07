import sys, numpy as np
sys.path.insert(0, r"Z:\driver")
from pathlib import Path
from scipy.optimize import minimize
import newbase_eval as NE, verified_eval as VE
from _common import load_all
Z = Path("Z:/"); yb = NE.yb
MS, M6, MEM, MDV, PARTS = VE._build(); POOL = MEM.mean(0); T2 = NE.T2; bT2 = np.abs(yb-T2).mean()
X, names, Y, pt, cov, folds, N = load_all()
def full_va(pairs):
    o = np.full(N, np.nan)
    for va, v in pairs: o[va] = v
    return o[VE.SUB]
# V18E variants (fold)
v18s = []
z = np.load(Z/"research/v20y_retrain/folds/fold_dev0.npz")
def v18_variant(path_glob):
    arr = np.full(N, np.nan)
    for f in ("dev0","dev1","dev2"):
        zz = np.load(Z/"research/v20ypool"/(path_glob % f))
        arr[zz["va"]] = zz["e"][:,1]
    return arr[VE.SUB]
v1 = np.full(N, np.nan)
for f in ("dev0","dev1","dev2"):
    zz = np.load(Z/"research/v20y_retrain/folds"/("fold_%s.npz" % f)); v1[zz["va"]] = zz["e"][:,1]
v18s.append(v1[VE.SUB])
for i in (2,3,4,5,6): v18s.append(v18_variant("v%d__%%s.npz" % i))
V18m = np.mean(v18s,0)
print("V18E single %.4f | V18E-multi(%d) %.4f" % (np.abs(yb-v18s[0]).mean(), len(v18s), np.abs(yb-V18m).mean()))
def row(root,name,seed):
    d={}
    for f in ("dev0","dev1","dev2"):
        with np.load(Z/root/"pool"/("%s__%d__%s.npz"%(name,seed,f))) as z: d[f]=z["time"]
    return NE.fa(d)
V7=np.mean([row("research/newpool3","v_ep500",270005)]+[row("research/newpool4",n,s) for n,s in (("m0017",280017),("m0037",280037),("m0025",280025),("m0008",280008),("m0013",280013),("m0051",280051))],0)
T=[row("research/rndpool","t%04d"%i,350000+i) for i in range(1,49)]; T=[r for r in T if r is not None]; TB=np.mean(T,0)
c8=[row("research/cfgpool","c8",s) for s in [340001,340002,340003]+[340021+i for i in range(9)]+[340051+i for i in range(12)]+[340063+i for i in range(12)]]; CB=np.mean(c8,0)
C=[("V18m",V18m),("V18E1",v18s[0]),("V7",V7),("trust48",TB),("c8",CB),("MDV",MDV),("POOL",POOL)]
A=np.stack([v for _,v in C],1)
f=lambda x: np.abs(yb-A@x).mean()
r=minimize(f,np.full(len(C),1.0/len(C)),method="SLSQP",bounds=[(0,1)]*len(C),constraints=({"type":"eq","fun":lambda x:x.sum()-1},),options={"maxiter":400,"ftol":1e-12})
print("weights:",{n:round(float(w),3) for (n,_),w in zip(C,r.x)})
base=A@r.x; print("greedy2 base MAE %.4f" % np.abs(yb-base).mean())
out={}
for lam in (1.0,1.25):
    p=T2+lam*(base-T2); p=p-(p.mean()-T2.mean())
    d=np.abs(yb-p).mean()-bT2
    nn=sum(1 for _,va,_ in PARTS if np.abs(yb[va]-p[va]).mean()<np.abs(yb[va]-T2[va]).mean())
    mx=max(abs(float(np.mean(p[va]-T2[va]))) for _,va,_ in PARTS)
    print("greedy2 lam=%.2f dMAE %+.5f gain@.045 %+.5f neg %d/30 maxshift %.4f"%(lam,d,0.045*(-d),nn,mx))
    out[lam]=(float(d),nn,float(mx))
np.save(Z/"research/greedy2_weights.npy", r.x)
Path(Z/"research/greedy2_report.txt").write_text(repr({"weights":{n:float(w) for (n,_),w in zip(C,r.x)},"base_mae":float(np.abs(yb-base).mean()),"out":out}),encoding="utf-8")