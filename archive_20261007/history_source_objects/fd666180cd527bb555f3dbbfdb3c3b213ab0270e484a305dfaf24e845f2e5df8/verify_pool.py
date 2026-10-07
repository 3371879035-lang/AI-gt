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
sp=np.array([int(r["spout_no"]) for r in rows])[SUB]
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
m6=float(np.abs(M6-y).mean()); sel=sorted([k for k,v in BEST.items() if np.abs(v-y).mean()<=m6+0.05])
POOL=np.mean(np.stack([BEST[k] for k in sel]),0)
T2=0.5*MDV+0.5*M6
ens=MEM.mean(0)
print("=== baseline sweep (2065 OOF rows) ===")
for nm,P in (("M6(old 6-seed base)",M6),("MDV(champion ref)",MDV),("MEM-mean(29-expert union)",ens),
             ("best single kit expert",MEM[np.argmin(np.abs(MEM-y).mean(1))]),("T2loc",T2),("RETRAINPOOL",POOL)):
    print("  %-28s MAE %.4f  (pool - it: %+.4f)" % (nm, np.abs(P-y).mean(), np.abs(POOL-y).mean()-np.abs(P-y).mean()))
print("\n=== spout split ===")
for s in (1,2):
    m=sp==s
    print("  spout %d (n=%d): M6 %.4f | MEM-mean %.4f | T2loc %.4f | POOL %.4f  (pool vs T2loc %+.4f, vs M6 %+.4f)" % (
        s,m.sum(),np.abs(M6[m]-y[m]).mean(),np.abs(ens[m]-y[m]).mean(),np.abs(T2[m]-y[m]).mean(),
        np.abs(POOL[m]-y[m]).mean(),np.abs(POOL[m]-y[m]).mean()-np.abs(T2[m]-y[m]).mean(),np.abs(POOL[m]-y[m]).mean()-np.abs(M6[m]-y[m]).mean()))
print("\n=== random-12 control, per spout (sampling = population, no selection) ===")
rs=np.random.RandomState(7)
for s in (1,2):
    m=sp==s; ds=[]
    for t in range(20):
        idx=rs.choice(len(BEST),12,replace=False)
        P=np.mean(np.stack([list(BEST.values())[i] for i in idx]),0)
        ds.append(np.abs(P[m]-y[m]).mean()-np.abs(M6[m]-y[m]).mean())
    print("  spout %d: random-12 vs M6  mean %+0.4f  min %+0.4f max %+0.4f  (20 draws)" % (s,np.mean(ds),min(ds),max(ds)))