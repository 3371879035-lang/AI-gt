"""Independent audit of stack3 (187 models): rebuild columns, verify local metrics,
fit honest per-partition weights, and QA tickets."""
import sys, time, io, json, zipfile, hashlib
import numpy as np
from pathlib import Path
sys.path.insert(0, r"Z:\driver")
import newbase_eval as NE, verified_eval as VE
from _common import load_all
from scipy.optimize import minimize
Z=Path("Z:/"); FL=("dev0","dev1","dev2")
def log(*a): print(*a,flush=True)
_X,_N2,_Y,_PT,_CV,_FOLDS,N=load_all()
MS,M6,MEM,MDV,PARTS=VE._build(); yb=NE.yb; T2=NE.T2; bT2=float(np.abs(yb-T2).mean())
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
            zz=np.load(Z/"research/v20y_retrain/folds"/("fold_%s.npz"%f)); arr[zz["va"]]=zz["e"][:,1]
    else:
        for f in FL:
            zz=np.load(Z/"research/v20ypool"/("v%d__%s.npz"%(i,f))); arr[zz["va"]]=zz["e"][:,1]
    cols.append(arr[VE.SUB]); names.append("v18_%d"%i)
for j in range(MEM.shape[0]): cols.append(MEM[j]); names.append("kit_%02d"%j)
A=np.stack(cols,1)
d=np.load(Z/"research/stack3_weights.npz",allow_pickle=True); w=d["w"].astype(float); saved=[str(x) for x in d["names"]]
log("A",A.shape,"saved",w.shape,"names_equal",names==saved)
assert names==saved and A.shape==(len(VE.SUB),len(w))
base=A@w; log("SAVED base MAE %.6f nonzero %d sum %.9f"%(np.abs(yb-base).mean(),int((w>1e-4).sum()),w.sum()))
for lam in (1.0,1.25,1.4):
    q=T2+lam*(base-T2); q=q-(q.mean()-T2.mean()); dd=float(np.abs(yb-q).mean()-bT2)
    nn=sum(1 for _,va,_ in PARTS if np.abs(yb[va]-q[va]).mean()<np.abs(yb[va]-T2[va]).mean())
    mx=max(abs(float(np.mean(q[va]-T2[va]))) for _,va,_ in PARTS)
    log("SAVED lam %.2f dMAE %+.5f gain@.045 %+.5f neg %d/30 maxshift %.4f"%(lam,dd,0.045*(-dd),nn,mx))
groups={"V18":[i for i,n in enumerate(names) if n.startswith("v18_")],
        "V7_loop8":[i for i,n in enumerate(names) if n.startswith("m00") and n!="m0037"],
        "kit29":[i for i,n in enumerate(names) if n.startswith("kit_")],
        "c8":[i for i,n in enumerate(names) if n.startswith("c8_")],
        "trust_t":[i for i,n in enumerate(names) if n.startswith("t") and n[1:].isdigit()],
        "d":[i for i,n in enumerate(names) if n.startswith("d") and n[1:].isdigit()],
        "r":[i for i,n in enumerate(names) if n.startswith("r") and n[1:].isdigit()],
        "other":[i for i,n in enumerate(names) if n in ("v_ep500","m0037")]}
log("FAMILY "+" | ".join("%s %.4f(nz%d)"%(g,float(w[idx].sum()),sum(w[i]>1e-4 for i in idx)) for g,idx in groups.items()))
# honest per-partition refit, full and no-V18
def fit_w(tr,w0,mask):
    Am=A[:,mask]
    r=minimize(lambda ww: np.abs(yb[tr]-Am[tr]@ww).mean(),w0,method="SLSQP",bounds=[(0,1)]*Am.shape[1],
               constraints=({"type":"eq","fun":lambda ww: ww.sum()-1},),options={"maxiter":150,"ftol":1e-7})
    ww=np.maximum(r.x,0); return ww/ww.sum()
def honest(tag,mask):
    nm=int(mask.sum()); Am=A[:,mask]
    w0=w[mask].copy(); w0=w0/w0.sum() if w0.sum()>1e-12 else np.full(nm,1.0/nm)
    ds=[]; ds2=[]; t0=time.time()
    for bk,va,tr in PARTS:
        wi=fit_w(tr,w0,mask); w0=wi.copy()
        btr=Am[tr]@wi; bva=Am[va]@wi; shift=float(np.mean(btr-T2[tr]))
        for lam,arr in ((1.0,ds),(1.25,ds2)):
            pred=T2[va]+lam*((bva-shift)-T2[va]); arr.append(float((np.abs(yb[va]-pred)-np.abs(yb[va]-T2[va])).mean()))
    for lam,arr in ((1.0,ds),(1.25,ds2)):
        a=np.array(arr); log("HONEST %-12s lam %.2f mean %+.5f neg %d/%d"%(tag,lam,a.mean(),int((a<0).sum()),len(a)))
    log("HONEST %-12s %.1fs"%(tag,time.time()-t0))
mask_full=np.ones(len(w),bool); mask_nov18=np.array([not n.startswith("v18_") for n in names]); mask_onlyv18=np.array([n.startswith("v18_") for n in names])
honest("full",mask_full); honest("no_V18",mask_nov18); honest("only_V18",mask_onlyv18)
# ticket QA on full 322 deployment
import build_newbase as B
kit=json.loads((Z/"research/lineUnion/T5_union29_kit/model/members.json").read_text(encoding="utf-8"))
def deploy(n):
    if n.startswith("m00"):
        with np.load(Z/"research/newpool4"/("pred_%s_full.npz"%n)) as z: return np.asarray(z["pred"][:,1],float)
    if n.startswith("c8_"):
        s=int(n.split("_")[1])
        with np.load(Z/"research/cfgpool"/("pred_c8_%d_full.npz"%s)) as z: return np.asarray(z["pred"][:,1],float)
    if n[0]=="d" and n[1:].isdigit():
        with np.load(Z/"research/newpool2"/("pred_%s_full.npz"%n[1:])) as z: return np.asarray(z["pred"][:,1],float)
    if n[0]=="t" and n[1:].isdigit():
        with np.load(Z/"research/rndpool"/("pred_t%04d_full.npz"%int(n[1:]))) as z: return np.asarray(z["pred"][:,1],float)
    if n[0]=="r" and n[1:].isdigit():
        with np.load(Z/"research/rndpool"/("pred_r%04d_full.npz"%int(n[1:]))) as z: return np.asarray(z["pred"][:,1],float)
    if n=="v_ep500":
        with np.load(Z/"research/newpool3"/"pred_v_ep500_full.npz") as z: return np.asarray(z["pred"][:,1],float)
    if n.startswith("v18_"):
        i=int(n.split("_")[1])
        if i==1:
            v=np.genfromtxt(Z/"research/v20y_retrain/pred_new/result.csv",delimiter=",",dtype=None,encoding="utf-8",names=True)
            return np.array([float(x) for x in v["pred_tap_time_len"]])
        with np.load(Z/"research/v20ypool"/("v%d_full.npz"%i)) as z: return np.asarray(z["e"][:,1],float)
    if n.startswith("kit_"):
        j=int(n.split("_")[1])
        with np.load(Z/"research/lineUnion/T5_union29_kit/model/experts"/kit[j]["npz"]) as z: return np.asarray(z["pred"][:,1],float)
    return None
basef=np.zeros(322); tot=0.0
for n,wi in zip(names,w):
    if wi<=1e-4: continue
    p=deploy(n); assert p is not None and p.shape==(322,),(n,None if p is None else p.shape)
    basef=basef+wi*p; tot+=wi
basef=basef/tot
z=np.load(Z/"research/v20y_retrain/deploy_parents.npz"); e0=z["e"][:,0]; a0=z["a"][:,0]
irons={"champ":B.iron,"k175":e0+1.75*(a0-e0)}; t2=B.t2_time
OUT=Path(r"D:\AI+钢铁1\DELIVER_22\stack3_greedy")
for lam in (1.0,1.25):
    T=t2+lam*(basef-t2); T=T-(T.mean()-t2.mean())
    for ik in ("champ","k175"):
        tag="stack3_s%03d_%s"%(int(lam*100),ik); p=OUT/("求放过_%s_bf_tap_predict_round2.zip"%tag)
        if not p.exists(): log("MISSING",tag); continue
        zf=zipfile.ZipFile(p); inner=zf.read("result.csv"); dd=np.genfromtxt(io.BytesIO(inner),delimiter=",",dtype=None,encoding="utf-8",names=True)
        ids=[str(x) for x in dd["sample_id"]]; ir=np.array([float(x) for x in dd["pred_tap_iron"]]); tt=np.array([float(x) for x in dd["pred_tap_time_len"]])
        log("TICKET %-18s zip %s inner %s ids %s tt-maxdiff %.1e ir-maxdiff %.1e mean-neutral %.1e mean|dT2| %.4f"%(
            tag,hashlib.sha256(p.read_bytes()).hexdigest()[:16],hashlib.sha256(inner).hexdigest()[:16],ids==B.ids,
            np.max(np.abs(tt-T)),np.max(np.abs(ir-irons[ik])),abs(tt.mean()-t2.mean()),np.mean(np.abs(tt-t2))))
log("AUDIT3 DONE")
