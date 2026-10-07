import numpy as np, json, csv, os
from pathlib import Path
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"
with (Z/"repro_repo/work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig",newline="") as fh:
    Y=np.array([[float(r["tap_iron"]),float(r["tap_time_len"])] for r in csv.DictReader(fh)])
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
FL=("dev0","dev1","dev2")
INC=np.load(str(Z/"research"/"iron_w07_oof.npy"))[:,1]
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
print("shapes 141:",{f:P141[f].shape for f in FL},"40:",{f:P40[f].shape for f in FL})
def wmape(p,f):
    va=F[F]; return 0
def wm(p,f):
    va=F[f]; return float(np.abs(p-Y[va,1]).sum()/np.abs(Y[va,1]).sum())
def align(p,f):
    va=F[f]; return p-(p.mean()-INC[va].mean())
def agg(M,q):
    S=np.sort(M,0); k=int(len(S)*q); return S[k:len(S)-k].mean(0)
def evaluate(builder,name):
    ds={}; ab={}
    for f in FL:
        p=align(builder(f),f); ab[f]=wm(p,f)
    ref=ab.copy() if name=="REF" else None
    return ab
REF={f:wm(align(agg(P141[f],0.0),f),f) for f in FL}
print("REF (=POOL141 equal-mean, aligned) abs WMAPE_time:",{f:round(REF[f],6) for f in FL},"mean %.6f"%np.mean(list(REF.values())))
rows=[]
def add(name,builder):
    ab={f:wm(align(builder(f),f),f) for f in FL}
    ds={f:50.0*(REF[f]-ab[f]) for f in FL}
    rows.append((name,float(np.mean(list(ds.values()))),min(ds.values()),ds,ab))
for pool,lab in ((lambda f:P141[f],"141"),(lambda f:np.vstack([P141[f],P40[f]]),"181")):
    add(lab+"_mean",lambda f,p=pool:agg(p(f),0.0))
    for q in (0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40):
        add("%s_trim%.2f"%(lab,q),lambda f,p=pool,q=q:agg(p(f),q))
    add(lab+"_median",lambda f,p=pool:np.median(p(f),0))
    for a in (0.25,0.50,0.75):
        add("%s_a%.2f_mean+trim15"%(lab,a),lambda f,p=pool,a=a: a*agg(p(f),0.0)+(1-a)*agg(p(f),0.15))
rows.sort(key=lambda r:-r[1])
print("\n%-26s %8s %8s   per-fold dS"%("aggregation","mean dS","min dS"))
for nm,m,mn,ds,ab in rows[:18]:
    print("%-26s %+8.4f %+8.4f   %s"%(nm,m,mn,{k:round(v,4) for k,v in ds.items()}))
json.dump([{"name":nm,"mean_dS":m,"min_dS":mn,"per_fold":{k:float(v) for k,v in ds.items()},"abs":{k:float(v) for k,v in ab.items()}} for nm,m,mn,ds,ab in rows],
          open(r"Z:\research\selfpool_sweep.json","w"),indent=1)
print("\nsaved Z:\\research\\selfpool_sweep.json")