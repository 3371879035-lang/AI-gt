import numpy as np, json, csv, glob, os
from pathlib import Path
Z=Path("Z:/")
with (Z/"repro_repo/work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig",newline="") as fh:
    Y=np.array([[float(r["tap_iron"]),float(r["tap_time_len"])] for r in csv.DictReader(fh)])
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
FL=("dev0","dev1","dev2")
P=np.load(str(Z/"research"/"iron_w07_oof.npy"))[:,0]
def wm(p,f):
    va=FOLDS[f]; return float(np.abs(p[va]-Y[va,0]).sum()/np.abs(Y[va,0]).sum())
inc={f:wm(P,f) for f in FL}
print("INCUMBENT iron WMAPE:",{f:round(inc[f],6) for f in FL},"mean %.6f"%np.mean(list(inc.values())))
variants={}
for q in sorted((Z/"research"/"iron11").glob("i11_*.npy")):
    nm=q.name[4:-4]  # NAME_MODE_fold
    body,fold=nm.rsplit("_",1)
    if fold not in FL: continue
    variants.setdefault(body,{})[fold]=np.load(str(q))
out={}
for body,fs in sorted(variants.items()):
    if len(fs)!=3:
        print("%-20s incomplete: %s"%(body,sorted(fs))); continue
    for w in (0.0,0.1,0.2,0.25,0.3,0.35,0.4,0.5,0.6,1.0):
        ds={}
        for f in FL:
            va=FOLDS[f]; c=np.asarray(fs[f],float)
            b=P.copy(); b[va]=(1-w)*P[va]+w*c
            ds[f]=50.0*(inc[f]-wm(b,f))
        if w==0.0: base=dict(ds)
        m=float(np.mean(list(ds.values())))
        out.setdefault(body,[]).append({"w":w,"dS":m,"per_fold":{k:float(v) for k,v in ds.items()},"allpos":bool(all(v>0 for v in ds.values()))})
    rows=out[body]
    best=max(rows,key=lambda r:r["dS"] if r["allpos"] else -9)
    mm=max(rows,key=lambda r:min(r["per_fold"].values()))
    print("\n%-20s"%body)
    for r in rows:
        print("  w=%.2f  dS=%+.4f  %s  %s"%(r["w"],r["dS"],{k:round(v,4) for k,v in r["per_fold"].items()},"ALLPOS" if r["allpos"] else ""))
    print("  best-consistent: w=%.2f dS=%+.4f | maximin(incl 0): w=%.2f min%+.4f"%(
        best["w"],best["dS"],mm["w"],min(mm["per_fold"].values())))
json.dump(out,open(r"Z:\research\iron11_eval.json","w"),indent=1)
print("\nsaved -> Z:\\research\\iron11_eval.json")