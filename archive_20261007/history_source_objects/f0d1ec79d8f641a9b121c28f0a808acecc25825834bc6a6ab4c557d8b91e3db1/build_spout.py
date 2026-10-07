import numpy as np, sys, os, glob, csv
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
from _common import load_all, REPO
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
rows=list(csv.DictReader(open(REPO/"work/v20y_final_20260926/data/train_samples.csv",encoding="utf-8-sig")))
sp_tr=np.array([int(r["spout_no"]) for r in rows])[SUB]
te=list(csv.DictReader(open(r"D:\AI+钢铁2\releases\steel2_20261001_22\MODEL_REPRODUCTION\data\test_samples.csv",encoding="utf-8-sig")))
sp_te=np.array([int(r["spout_no"]) for r in te])
print("test spout mix: spout1 %d / spout2 %d (%.1f%% / %.1f%%)" % ((sp_te==1).sum(),(sp_te==2).sum(),100*(sp_te==1).mean(),100*(sp_te==2).mean()))
print("train(OOF) mix: spout1 %d / spout2 %d" % ((sp_tr==1).sum(),(sp_tr==2).sum()))
B=r"Z:\research"; BEST={}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(B+"\\"+d+r"\pool\*.npz")):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        d2={}; ok=True
        for f in FL:
            q=p.replace("__dev0","__"+f) if "__dev0" in bn else p
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(FO[f]): ok=False;break
            d2[f]=a
        if ok: BEST[(d,bn.split("__")[0],bn.split("__")[1])]=fa(d2)
m6=float(np.abs(M6-y).mean()); keys=sorted([k for k,v in BEST.items() if np.abs(v-y).mean()<=m6+0.05])
POOL=np.mean(np.stack([BEST[k] for k in keys]),0); T2=0.5*MDV+0.5*M6
routed=np.where(sp_tr==1, POOL, T2)
print("\nrouted OOF: overall MAE %.4f  gain vs T2loc %+.4f" % (np.abs(routed-y).mean(), np.abs(routed-y).mean()-np.abs(T2-y).mean()))
for s in (1,2):
    m=sp_tr==s
    print("   spout %d: routed %.4f | T2loc %.4f | POOL %.4f" % (s,np.abs(routed[m]-y[m]).mean(),np.abs(T2[m]-y[m]).mean(),np.abs(POOL[m]-y[m]).mean()))
for f in FL:
    m=FC[SUB]==FC[FO[f]][0]
    print("   %s: routed %.4f vs T2loc %.4f (%+.4f)" % (f,np.abs(routed[m]-y[m]).mean(),np.abs(T2[m]-y[m]).mean(),np.abs(routed[m]-y[m]).mean()-np.abs(T2[m]-y[m]).mean()))
# deployment rms for routed (needs full preds)
full={}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(B+"\\"+d+r"\pred_*_full.npz")):
        z=np.load(p)
        if "pred" not in z.files or z["pred"].shape!=(322,2): continue
        base=os.path.basename(p)[5:-9]; parts=base.split("_")
        full[(d,"_".join(parts[:-1]),parts[-1])]=z["pred"][:,1]
use=[k for k in keys if k in full]
POOL_DEP=np.mean(np.stack([full[k] for k in use]),0)
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as f: rr=list(csv.reader(f))
ids=[r[0] for r in rr[1:]]; iron=[r[1] for r in rr[1:]]; t2dep=np.array([float(r[2]) for r in rr[1:]])
routed_dep=np.where(sp_te==1, POOL_DEP, t2dep); routed_dep=routed_dep-(routed_dep.mean()-t2dep.mean())
print("   deployment routed rms %.4f (pool-only %.4f)" % (float(np.sqrt(((routed_dep-t2dep)**2).mean())), float(np.sqrt(((POOL_DEP-t2dep)**2).mean()))))
import zipfile, hashlib
p=r"D:\AI+钢铁1\RETRAINPOOL_SPOUT_result.csv"; z=r"D:\AI+钢铁1\求放过_RETRAINPOOL_SPOUT_bf_tap_predict_round2.zip"
with open(p,"w",newline="",encoding="utf-8") as f:
    f.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,routed_dep): f.write("%s,%s,%.10f\n"%(sid,ir,tv))
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(p,"result.csv")
print("   built %s zip %s inner %s" % (os.path.basename(z), hashlib.sha256(open(z,'rb').read()).hexdigest()[:20], hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()[:20]))