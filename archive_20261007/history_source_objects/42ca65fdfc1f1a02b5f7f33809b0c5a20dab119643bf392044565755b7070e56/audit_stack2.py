"""Independent audit of stack2: rebuild columns, verify metrics, ablate families,
and fit weights out-of-sample per partition (honest stack protocol)."""
import sys, json, time
import numpy as np
from pathlib import Path
sys.path.insert(0, r"Z:\driver")
import newbase_eval as NE, verified_eval as VE
from _common import load_all
from scipy.optimize import minimize

Z = Path("Z:/"); FL = ("dev0","dev1","dev2")
def log(*a): print(*a, flush=True)

_X,_N2,_Y,_PT,_CV,_FOLDS,N = load_all()
MS, M6, MEM, MDV, PARTS = VE._build()
yb = NE.yb; T2 = NE.T2; bT2 = float(np.abs(yb-T2).mean())
log("SUB rows", len(VE.SUB), "yb", yb.shape, "T2", T2.shape, "BASE T2 MAE %.6f" % bT2)

def fa_from(root, name, seed):
    d = {}
    for f in FL:
        p = Z/root/"pool"/("%s__%d__%s.npz" % (name, seed, f))
        if not p.exists(): return None
        with np.load(p) as z: d[f] = z["time"]
    return NE.fa(d)

cols=[]; names=[]
for s in [260927,260940,260941,260942,260943,260944,260945,260946,260947,260948,260949,260950,260951,260952,260953,260954,260955]+[320001+i for i in range(12)]:
    r=fa_from("research/newpool2","d16",s)
    if r is not None: cols.append(r); names.append("d%d"%s)
for s in [340001,340002,340003]+[340021+i for i in range(9)]+[340051+i for i in range(12)]+[340063+i for i in range(12)]:
    r=fa_from("research/cfgpool","c8",s)
    if r is not None: cols.append(r); names.append("c8_%d"%s)
for i in range(1,49):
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
            zz=np.load(Z/"research/v20y_retrain/folds"/("fold_%s.npz"%f)); arr[zz["va"]]=zz["e"][:,1]
    else:
        for f in FL:
            zz=np.load(Z/"research/v20ypool"/("v%d__%s.npz"%(i,f))); arr[zz["va"]]=zz["e"][:,1]
    cols.append(arr[VE.SUB]); names.append("v18_%d"%i)
for j in range(MEM.shape[0]):
    cols.append(MEM[j]); names.append("kit_%02d"%j)
A=np.stack(cols,1)
d=np.load(Z/"research/stack2_weights.npz",allow_pickle=True); w=d["w"].astype(float); saved=[str(x) for x in d["names"]]
log("A", A.shape, "saved", w.shape, "names_equal", names==saved)
if names!=saved:
    for i,(a,b) in enumerate(zip(names,saved)):
        if a!=b: log("first name diff",i,a,b); break
assert names==saved and A.shape==(len(VE.SUB),len(w))
base=A@w
log("SAVED WEIGHTS VERIFY: base MAE %.6f | nonzero %d | sum %.9f | HHI %.5f | effN %.2f" % (
    np.abs(yb-base).mean(), int((w>1e-4).sum()), w.sum(), float((w*w).sum()), 1/float((w*w).sum())))
# independent re-optimisation from uniform start
p=A.shape[1]
t0=time.time()
r=minimize(lambda ww: np.abs(yb-A@ww).mean(), np.full(p,1.0/p), method="SLSQP", bounds=[(0,1)]*p,
           constraints=({"type":"eq","fun":lambda ww: ww.sum()-1},), options={"maxiter":200,"ftol":1e-8})
wr=np.maximum(r.x,0); wr=wr/wr.sum()
log("REOPT status", r.success, r.message, "%.1fs"%(time.time()-t0), "MAE %.6f" % np.abs(yb-A@wr).mean(),
    "maxdiff saved %.2e" % np.max(np.abs(wr-w)), "nz %d" % int((wr>1e-4).sum()))
def metrics(ww, tag):
    b=A@ww
    rows=[]
    for lam in (1.0,1.25,1.5):
        q=T2+lam*(b-T2); q=q-(q.mean()-T2.mean())
        dd=float(np.abs(yb-q).mean()-bT2)
        nn=sum(1 for _,va,_ in PARTS if np.abs(yb[va]-q[va]).mean()<np.abs(yb[va]-T2[va]).mean())
        mx=max(abs(float(np.mean(q[va]-T2[va]))) for _,va,_ in PARTS)
        buckets={1:[],2:[],3:[]}
        for bk,va,tr in PARTS:
            buckets[bk].append(float((np.abs(yb[va]-q[va])-np.abs(yb[va]-T2[va])).mean()))
        bm={k:float(np.mean(v)) for k,v in buckets.items()}
        rows.append((lam,dd,nn,mx,bm))
        log("%-22s lam %.2f dMAE %+.5f gain@.045 %+.5f neg %d/30 maxshift %.4f buckets %.5f/%.5f/%.5f" % (
            tag,lam,dd,0.045*(-dd),nn,mx,bm[1],bm[2],bm[3]))
    return b,rows
base, saved_metrics = metrics(w, "SAVED")
# family masks
def is_t(n): return n.startswith("t") and n[1:].isdigit()
def is_d(n): return n.startswith("d") and n[1:].isdigit()
def is_r(n): return n.startswith("r") and n[1:].isdigit()
groups={
 "V18": [i for i,n in enumerate(names) if n.startswith("v18_")],
 "V7_loop8": [i for i,n in enumerate(names) if n.startswith("m00") and n!="m0037"],
 "m0037": [i for i,n in enumerate(names) if n=="m0037"],
 "kit_shipped29": [i for i,n in enumerate(names) if n.startswith("kit_")],
 "c8": [i for i,n in enumerate(names) if n.startswith("c8_")],
 "trust_t": [i for i,n in enumerate(names) if is_t(n)],
 "rnd_r": [i for i,n in enumerate(names) if is_r(n)],
 "d16": [i for i,n in enumerate(names) if is_d(n)],
 "v_ep500": [i for i,n in enumerate(names) if n=="v_ep500"],
}
log("FAMILY WEIGHTS: " + " | ".join("%s %.4f(nz%d)"%(g,float(w[idx].sum()),sum(w[i]>1e-4 for i in idx)) for g,idx in groups.items()))
for g,idx in groups.items():
    wr=w.copy(); wr[idx]=0.0
    if wr.sum()<=0: continue
    wr=wr/wr.sum()
    metrics(wr, "excl_"+g)
# only unproven-new mechanisms (exclude V18, m00 loop8, kit)
mask_keep=[i for i,n in enumerate(names) if not (n.startswith("v18_") or n.startswith("m00") or n.startswith("kit_"))]
wr=np.zeros_like(w); wr[mask_keep]=w[mask_keep]; wr=wr/wr.sum()
metrics(wr, "excl_V18_V7_kit")
# honest weights: fit on each partition train only, evaluate val with train-level centring
def fit_w(tr, w0, mask):
    Am=A[:,mask]; yt=yb[tr]; At=Am[tr]
    rr=minimize(lambda ww: np.abs(yt-At@ww).mean(), w0, method="SLSQP", bounds=[(0,1)]*Am.shape[1],
                constraints=({"type":"eq","fun":lambda ww: ww.sum()-1},),
                options={"maxiter":150,"ftol":1e-7})
    ww=np.maximum(rr.x,0); return ww/ww.sum(), rr
def honest_eval(tag, splits, mask=None):
    if mask is None: mask=np.ones(p,bool)
    mask=np.asarray(mask,bool); nmask=int(mask.sum()); Am=A[:,mask]
    wsub=w[mask].copy(); w0=wsub/wsub.sum() if wsub.sum()>1e-12 else np.full(nmask,1.0/nmask)
    lams={1.0:[],1.25:[]}; allrows=[]; ws=[]
    t0=time.time()
    for j,(bk,va,tr) in enumerate(splits):
        wi,rr=fit_w(tr,w0,mask); w0=wi.copy()
        btr=Am[tr]@wi; bva=Am[va]@wi; shift=float(np.mean(btr-T2[tr]))
        row={"idx":j,"bucket":bk,"base_mae":float(np.abs(yb[va]-bva).mean())}
        for lam in (1.0,1.25):
            pred=T2[va]+lam*((bva-shift)-T2[va])
            d=float((np.abs(yb[va]-pred)-np.abs(yb[va]-T2[va])).mean())
            lams[lam].append(d); row["d%.2f"%lam]=d
        allrows.append(row); ws.append(wi)
    for lam in (1.0,1.25):
        arr=np.array(lams[lam])
        log("HONEST %-16s lam %.2f mean %+.5f neg %d/%d min %+.5f max %+.5f buckets %.5f/%.5f/%.5f" % (
            tag,lam,arr.mean(),int((arr<0).sum()),len(arr),arr.min(),arr.max(),
            float(np.mean([r["d%.2f"%lam] for r in allrows if r["bucket"]==1])),
            float(np.mean([r["d%.2f"%lam] for r in allrows if r["bucket"]==2])),
            float(np.mean([r["d%.2f"%lam] for r in allrows if r["bucket"]==3]))))
    W=np.stack(ws)
    top=np.argsort(-W.mean(0))[:6]; nm=[n for n,keep in zip(names,mask) if keep]
    log("HONEST %-16s weight max-std %.5f effN(mean) %.2f top %s ; %.1fs" % (
        tag,float(np.max(np.std(W,0))),1/float(np.sum(W.mean(0)**2)),",".join(nm[i] for i in top),time.time()-t0))
    return allrows, lams, W
# honest 30-partition runs for full pool and families removed
mask_full=np.ones(p,bool)
mask_nokit=np.array([not n.startswith("kit_") for n in names])
mask_nov18=np.array([not n.startswith("v18_") for n in names])
mask_nov7=np.array([not (n.startswith("m00")) for n in names])
mask_nov18v7=mask_nov18 & mask_nov7
mask_nov18v7kit=mask_nov18v7 & mask_nokit
mask_onlyv18=np.array([n.startswith("v18_") for n in names])
for tag,mk in (("full",mask_full),("no_kit",mask_nokit),("no_V18",mask_nov18),("no_V7",mask_nov7),("no_V18_V7",mask_nov18v7),("no_V18_V7_kit",mask_nov18v7kit),("only_V18",mask_onlyv18)):
    rows30x,lams30x,W30x=honest_eval("30p_"+tag,PARTS,mk)
    if tag=="full": rows30,lams30,W30=rows30x,lams30x,W30x

# original-fold CV (hold out each of dev0/dev1/dev2)
FLIST=("dev0","dev1","dev2")
fc=np.full(N,-1)
for ci,f in enumerate(FLIST): fc[np.asarray(_FOLDS[f]["valid"])]=ci
fcs=fc[VE.SUB]
splits=[]
for ci,f in enumerate(FLIST):
    va=fcs==ci; tr=~va; splits.append((ci+1,va,tr))
rows3, lams3, W3 = honest_eval("origfold3", splits)
# save honest summaries
np.savez_compressed(Z/"research/stack2_audit.npz",
    A_rows=30, honest30=np.array(lams30[1.0]), honest30_l125=np.array(lams30[1.25]),
    honest3=np.array(lams3[1.0]), honest3_l125=np.array(lams3[1.25]))
log("AUDIT DONE")
