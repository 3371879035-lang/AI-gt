import numpy as np, sys, os, glob, csv, io, zipfile, hashlib, json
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
B=r"Z:\research"
# 1) reference deployment (T2 / E235 iron+ids)
REF=r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv"
with open(REF, encoding="utf-8-sig", newline="") as f: rr=list(csv.reader(f))
hdr, rows = rr[0], rr[1:]
ids=[r[0] for r in rows]; iron=[r[1] for r in rows]; t2=np.array([float(r[2]) for r in rows])
IRON=[float(x) for x in iron]
print("ref rows=%d ids_unique=%d" % (len(rows), len(set(ids))))
# 2) OOF filter: keep arrays within +0.05 s of M6
BEST={}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(B+"\\"+d+r"\pool\*.npz")):
        base=os.path.basename(p)
        if "__" not in base: continue
        tag=base.split("__")[0]; seed=base.split("__")[1]
        d2={}; ok=True
        for f in FL:
            q=p.replace("__dev0","__"+f) if "__dev0" in base else p.replace("__"+f,"__"+f)
            if not os.path.exists(q): ok=False;break
            z=np.load(q); a=z["time"]
            if len(a)!=len(FO[f]): ok=False;break
            d2[f]=a
        if ok: BEST[(d,tag,seed)]=fa(d2)
for i,(t,s) in enumerate(MS): BEST[("kit",t,str(s))]=MEM[i]
m6=float(np.abs(M6-y).mean()); sel=[k for k,v in BEST.items() if np.abs(v-y).mean()<=m6+0.05]
print("OOF arrays total=%d  kept (<= M6+0.05s)=%d" % (len(BEST),len(sel)))
POOF=np.mean(np.stack([BEST[k] for k in sel]),0)
gain=float(np.abs(POOF-y).mean()-np.abs(M6-y).mean()); print("pooled OOF MAE %.4f vs M6 %.4f (%+.4f) vs T2(0.5MDV+0.5M6) %.4f" % (
   np.abs(POOF-y).mean(), m6, gain, np.abs(0.5*MDV+0.5*M6-y).mean()))
# 3) full-pred files for the same (family,tag,seed) keys
full={}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4","newpool3","newpool5","newpool6"):
    for p in sorted(glob.glob(B+"\\"+d+r"\pred_*_full.npz")):
        z=np.load(p)
        if "pred" not in z.files: continue
        P=z["pred"]
        if P.shape!=(322,2): print("skip shape",p,P.shape); continue
        base=os.path.basename(p)[5:-9]      # strip pred_ and _full.npz
        parts=base.split("_"); tag="_".join(parts[:-1]); seed=parts[-1]
        full[(d,tag,seed)]=P
print("full-pred files: %d" % len(full))
use=[k for k in sel if k in full]
print("keys used for deployment: %d" % len(use))
if len(use)<20: print("WARNING low overlap; sample keys:", list(sel)[:5], list(full)[:5])
T=np.stack([full[k][:,2-1] for k in use])   # col index 1 = time
tp=T.mean(0)
tp=tp-(tp.mean()-t2.mean())
print("deployment time col: mean %.4f (ref %.4f), mean|d| vs T2 %.4f, rms %.4f, max %.4f" % (
    tp.mean(), t2.mean(), np.abs(tp-t2).mean(), float(np.sqrt(((tp-t2)**2).mean())), np.abs(tp-t2).max()))
out=r"D:\AI+钢铁1\求放过_RETRAINPOOL_bf_tap_predict_round2.zip"
csvp=r"D:\AI+钢铁1\RETRAINPOOL_result.csv"
with open(csvp,"w",newline="",encoding="utf-8") as f:
    f.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,tp): f.write("%s,%s,%.10f\n" % (sid,ir,tv))
with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(csvp,"result.csv")
print("zip %s sha256 %s" % (out, hashlib.sha256(open(out,'rb').read()).hexdigest()))
print("inner sha256 %s" % hashlib.sha256(zipfile.ZipFile(out).read("result.csv")).hexdigest())
# QA
with zipfile.ZipFile(out) as z: assert z.namelist()==["result.csv"], z.namelist()
r2=list(csv.reader(io.StringIO(zipfile.ZipFile(out).read("result.csv").decode("utf-8-sig"))))
assert len(r2)==323 and [x[0] for x in r2[1:]]==ids and [x[1] for x in r2[1:]]==iron
print("QA ok: 322 rows, ids+iron strings byte-identical to E235/T2 reference")
json.dump({"keys":len(use),"oof_pool_mae":float(np.abs(POOF-y).mean()),"m6":m6,
           "t2_local":float(np.abs(0.5*MDV+0.5*M6-y).mean())}, open(r"Z:\logs\retrainpool_build.json","w"))