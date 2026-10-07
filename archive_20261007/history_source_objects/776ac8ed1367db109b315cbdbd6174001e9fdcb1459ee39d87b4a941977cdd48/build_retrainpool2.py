import numpy as np, sys, os, glob, csv, io, zipfile, hashlib
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
from _common import load_all
SUB=VE.SUB; y=VE.y[SUB]
MS,M6,MEM,MDV,PARTS=VE._build()
X,names,Y,pt,cover,folds,n=load_all()
FL=("dev0","dev1","dev2"); FO={f:np.asarray(folds[f]["valid"]) for f in FL}
FC=np.full(n,-1); POS=np.full(n,-1)
for ci,f in enumerate(FL): FC[FO[f]]=ci; POS[FO[f]]=np.arange(len(FO[f]))
def fa(a):
    o=np.zeros(len(SUB))
    for ci,f in enumerate(FL):
        m=FC[SUB]==ci; o[m]=a[f][POS[SUB[m]]]
    return o
B=r"Z:\research"; BEST={}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(B+"\\"+d+r"\pool\*.npz")):
        base=os.path.basename(p)
        if "__" not in base: continue
        tag=base.split("__")[0]; seed=base.split("__")[1]; d2={}; ok=True
        for f in FL:
            q=p.replace("__dev0","__"+f) if "__dev0" in base else p
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(FO[f]): ok=False;break
            d2[f]=a
        if ok: BEST[(d,tag,seed)]=fa(d2)
for i,(t,s) in enumerate(MS): BEST[("kit",t,str(s))]=MEM[i]
m6=float(np.abs(M6-y).mean()); sel=[k for k,v in BEST.items() if np.abs(v-y).mean()<=m6+0.05]
POOF=np.mean(np.stack([BEST[k] for k in sel]),0)
T2=0.5*MDV+0.5*M6
full={}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4","newpool3","newpool5","newpool6"):
    for p in sorted(glob.glob(B+"\\"+d+r"\pred_*_full.npz")):
        z=np.load(p)
        if "pred" not in z.files or z["pred"].shape!=(322,2): continue
        base=os.path.basename(p)[5:-9]; parts=base.split("_"); full[(d,"_".join(parts[:-1]),parts[-1])]=z["pred"][:,1]
use=[k for k in sel if k in full]
POOL_DEP=np.mean(np.stack([full[k] for k in use]),0)
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as f: rr=list(csv.reader(f))
ids=[r[0] for r in rr[1:]]; iron=[r[1] for r in rr[1:]]; t2dep=np.array([float(r[2]) for r in rr[1:]])
print("per-fold MAE  T2loc   POOL   M6")
cm=lambda P: (np.abs(P-y).mean(), *[np.abs(P[FC[SUB]==FC[FO[f]][0]]-y[FC[SUB]==FC[FO[f]][0]]).mean() for f in FL])
for nm,P in (("T2loc",T2),("POOL",POOF),("M6",M6)):
    a=cm(P); print("  %-6s overall %.4f | dev0 %.4f dev1 %.4f dev2 %.4f" % (nm,a[0],a[1],a[2],a[3]))
print("\n w    OOF MAE(w*T2loc+(1-w)*POOL)  gain_vs_T2loc   deploy rms vs T2 col")
for w in (0.0,0.25,0.4,0.5,0.6,0.75,1.0):
    P=w*T2+(1-w)*POOF; d=w*t2dep+(1-w)*POOL_DEP
    d=d-(d.mean()-t2dep.mean())
    print("  %.2f   %.4f            %+.4f          %.4f" % (w,np.abs(P-y).mean(),np.abs(P-y).mean()-np.abs(T2-y).mean(),float(np.sqrt(((d-t2dep)**2).mean()))))
def build(w,name,note):
    dep=w*t2dep+(1-w)*POOL_DEP; dep=dep-(dep.mean()-t2dep.mean())
    p=r"D:\AI+钢铁1\%s_result.csv"%name; z=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%name
    with open(p,"w",newline="",encoding="utf-8") as f:
        f.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid,ir,tv in zip(ids,iron,dep): f.write("%s,%s,%.10f\n"%(sid,ir,tv))
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(p,"result.csv")
    hz=hashlib.sha256(open(z,'rb').read()).hexdigest(); hi=hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()
    r2=list(csv.reader(io.StringIO(zipfile.ZipFile(z).read("result.csv").decode("utf-8-sig"))))
    ok = len(r2)==323 and [x[0] for x in r2[1:]]==ids and [x[1] for x in r2[1:]]==iron
    print("built %-20s w=%.2f rms %.4f zip %s inner %s QA %s" % (name,w,float(np.sqrt(((dep-t2dep)**2).mean())),hz[:16],hi[:16],ok))
    return hz,hi
print()
build(0.0,"RETRAINPOOL",  "full pool")
build(0.5,"RETRAINPOOL_HALF","half T2 + half pool")