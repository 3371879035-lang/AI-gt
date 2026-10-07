"""Independent audit of unc stack (187 models, negative weights allowed)."""
import sys,time
import numpy as np
from pathlib import Path
sys.path.insert(0,r"Z:\driver")
import newbase_eval as NE, verified_eval as VE
from _common import load_all
from scipy.optimize import minimize
Z=Path("Z:/"); FL=("dev0","dev1","dev2")
def log(*a): print(*a,flush=True)
_X,_N2,_Y,_PT,_CV,_FOLDS,N=load_all(); MS,M6,MEM,MDV,PARTS=VE._build()
yb=NE.yb; T2=NE.T2; bT2=float(np.abs(yb-T2).mean())
def fa_from(root,name,seed):
    d={}
    for f in FL:
        p=Z/root/"pool"/("%s__%d__%s.npz"%(name,seed,f))
        if not p.exists(): return None
        with np.load(p) as z: d[f]=z["time"]
    return NE.fa(d)
cols=[]; names=[]
for s in [260927,260940,260941,260942,260943,260944,260945,260946,260947,260948,260949,260950,260951,260952,260953,260954,260955]+[320001+i for i in range(12)]:
    r=fa_from("research/newpool2","d16",s)
    if r is not None: cols.append(r); names.append("d%d"%s)
for s in [340001,340002,340003]+[340021+i for i in range(9)]+[340051+i for i in range(12)]+[340063+i for i in range(12)]:
    r=fa_from("research/cfgpool","c8",s)
    if r is not None: cols.append(r); names.append("c8_%d"%s)
for i in range(1,65):
    r=fa_from("research/rndpool","t%04d"%i,350000+i)
    if r is not None: cols.append(r); names.append("t%d"%i)
for i in range(1,17):
    r=fa_from("research/rndpool","r%04d"%i,350000+i)
    if r is not None: cols.append(r); names.append("r%d"%i)
for n,s in (("v_ep500",270005),("m0017",280017),("m0037",280037),("m0025",280025),("m0008",280008),("m0013",280013),("m0051",280051)):
    root="research/newpool3" if n=="v_ep500" else "research/newpool4"
    r=fa_from(root,n,s)
    if r is not None: cols.append(r); names.append(n)
for i in (1,2,3,4,5,6):
    arr=np.full(N,np.nan)
    if i==1:
        for f in FL:
            z=np.load(Z/"research/v20y_retrain/folds"/("fold_%s.npz"%f)); arr[z["va"]]=z["e"][:,1]
    else:
        for f in FL:
            z=np.load(Z/"research/v20ypool"/("v%d__%s.npz"%(i,f))); arr[z["va"]]=z["e"][:,1]
    cols.append(arr[VE.SUB]); names.append("v18_%d"%i)
for j in range(MEM.shape[0]): cols.append(MEM[j]); names.append("kit_%02d"%j)
A=np.stack(cols,1); d=np.load(Z/"research/unc_weights.npz",allow_pickle=True); w=d["w"].astype(float); saved=[str(x) for x in d["names"]]
log("A",A.shape,"saved",w.shape,"names_equal",names==saved)
assert names==saved and A.shape==(len(VE.SUB),len(w))
base=A@w
log("UNC SAVED base MAE %.6f sum %.8f absnz %d L1 %.4f min %.5f max %.5f"%(np.abs(yb-base).mean(),w.sum(),int((np.abs(w)>1e-6).sum()),np.abs(w).sum(),w.min(),w.max()))
for lam in (1.0,1.25):
    q=T2+lam*(base-T2); q=q-(q.mean()-T2.mean()); dd=float(np.abs(yb-q).mean()-bT2)
    nn=sum(1 for _,va,_ in PARTS if np.abs(yb[va]-q[va]).mean()<np.abs(yb[va]-T2[va]).mean())
    mx=max(abs(float(np.mean(q[va]-T2[va]))) for _,va,_ in PARTS)
    log("UNC SAVED lam %.2f dMAE %+.5f gain@.045 %+.5f neg %d/30 maxshift %.4f"%(lam,dd,0.045*(-dd),nn,mx))
# full-data reoptimisation with analytic subgradient, no bounds, sum-to-1
def obj(w): return float(np.abs(yb-A@w).mean())
def jac(w): return A.T@np.sign(A@w-yb)/len(yb)
cons=({"type":"eq","fun":lambda w: w.sum()-1},)
for tag,w0 in (("from_saved",w.copy()),("from_uniform",np.full(len(w),1.0/len(w)))):
    t0=time.time(); r=minimize(obj,w0,method="SLSQP",jac=jac,constraints=cons,options={"maxiter":500,"ftol":1e-10})
    wr=r.x
    log("FULL REOPT %-12s status %s it %d obj %.6f sum %.8f L1 %.4f maxdiff %.4f %.1fs"%(tag,str(r.success),int(r.nit),obj(wr),wr.sum(),np.abs(wr).sum(),np.max(np.abs(wr-w)),time.time()-t0))
# honest per-partition refits
def honest_unc(tag,splits):
    w0=w.copy(); rows=[]; ws=[]; t0=time.time()
    for j,(bk,va,tr) in enumerate(splits):
        At=A[tr]; yt=yb[tr]
        def f(ww): return float(np.abs(yt-At@ww).mean())
        def g(ww): return At.T@np.sign(At@ww-yt)/len(yt)
        r=minimize(f,w0,method="SLSQP",jac=g,constraints=({"type":"eq","fun":lambda ww: ww.sum()-1},),options={"maxiter":300,"ftol":1e-8})
        wi=r.x; w0=wi.copy()
        btr=At@wi; bva=A[va]@wi; shift=float(np.mean(btr-T2[tr]))
        row={"j":j,"bucket":bk,"train_obj":f(wi),"val_mae":float(np.abs(yb[va]-bva).mean()),"L1":float(np.abs(wi).sum()),"min":float(wi.min()),"max":float(wi.max()),"ok":bool(r.success),"nit":int(r.nit)}
        for lam in (1.0,1.25):
            pred=T2[va]+lam*((bva-shift)-T2[va]); row["d%.2f"%lam]=float((np.abs(yb[va]-pred)-np.abs(yb[va]-T2[va])).mean())
        rows.append(row); ws.append(wi)
    for lam in (1.0,1.25):
        arr=np.array([r["d%.2f"%lam] for r in rows])
        log("HONEST-UNC %-10s lam %.2f mean %+.5f neg %d/%d min %+.5f max %+.5f buckets %.5f/%.5f/%.5f"%(tag,lam,arr.mean(),int((arr<0).sum()),len(arr),arr.min(),arr.max(),
            np.mean([r["d%.2f"%lam] for r in rows if r["bucket"]==1]),np.mean([r["d%.2f"%lam] for r in rows if r["bucket"]==2]),np.mean([r["d%.2f"%lam] for r in rows if r["bucket"]==3])))
    W=np.stack(ws)
    log("HONEST-UNC %-10s weight diagnostics mean L1 %.3f min %.4f max %.4f trainobj %.5f valMAE %.5f %.1fs"%(tag,np.mean([r["L1"] for r in rows]),np.mean([r["min"] for r in rows]),np.mean([r["max"] for r in rows]),np.mean([r["train_obj"] for r in rows]),np.mean([r["val_mae"] for r in rows]),time.time()-t0))
    return rows,ws
rows30,ws30=honest_unc("30parts",PARTS)
# original fold 3
fc=np.full(N,-1)
for ci,f in enumerate(FL): fc[np.asarray(_FOLDS[f]["valid"])]=ci
fcs=fc[VE.SUB]; splits=[(ci+1,fcs==ci,fcs!=ci) for ci in range(3)]
rows3,ws3=honest_unc("origfold3",splits)
np.savez_compressed(Z/"research/unc_audit.npz",w30=np.stack(ws30),w3=np.stack(ws3))
log("UNC AUDIT DONE")
