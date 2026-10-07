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
m6=float(np.abs(M6-y).mean()); keys=sorted([k for k,v in BEST.items() if np.abs(v-y).mean()<=m6+0.05])
POOL=np.mean(np.stack([BEST[k] for k in keys]),0); T2=0.5*MDV+0.5*M6
ep=np.abs(POOL-y)-np.abs(T2-y)
rs=np.random.RandomState(99)
print("paired |err| difference (POOL - T2loc), bootstrap 95%% CI over rows:")
for lab,m in (("ALL",np.ones(len(y),bool)),("spout1",sp==1),("spout2",sp==2)):
    d=ep[m]; bs=np.array([d[rs.randint(0,len(d),len(d))].mean() for _ in range(4000)])
    print("  %-7s n=%4d  mean %+0.4f  CI [%+0.4f, %+0.4f]  P(gain<0)=%.3f" % (lab,m.sum(),d.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5),(bs<0).mean()))