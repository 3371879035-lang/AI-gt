"""Final TIME sweep on 3 dev folds (aligned protocol). Self-trained base + optional partner layers."""
import numpy as np, json, csv
from pathlib import Path
Z=Path("Z:/")
with (Z/"repro_repo/work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig",newline="") as fh:
    Y=np.array([[float(r["tap_iron"]),float(r["tap_time_len"])] for r in csv.DictReader(fh)])
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
FL=("dev0","dev1","dev2"); PAR=np.load(str(Z/"research"/"iron_w07_oof.npy"))[:,1]
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
A181={f:np.vstack([P141[f],P40[f]]) for f in FL}
def med181(f): return np.median(A181[f],0)
def trim141(f,q=0.15):
    S=np.sort(P141[f],0); k=int(len(S)*q); return S[k:len(S)-k].mean(0)
def wm(p,f):
    va=F[f]; return float(np.abs(p-Y[va,1]).sum()/np.abs(Y[va,1]).sum())
def al(p,f):
    va=F[f]; return p-(p.mean()-PAR[va].mean())
part={}
for nm in ("tabpfn","tabpfn35","tabpfn_lowskew","tabpfn_small"):
    d={}
    for f in FL:
        q=Z/"research"/"tabpfn"/("%s_%s.npy"%(nm,f))
        if q.exists(): d[f]=np.load(str(q))
    if len(d)==3: part[nm]=d
print("partners with 3 folds:",sorted(part))
rec={
 "R0_SELF181_median": lambda f: med181(f),
 "R1_DUO141_recipe": lambda f: 0.86*trim141(f)+0.10*part["tabpfn"][f]+0.04*part["tabpfn35"][f],
 "R2_180med+10p25": lambda f: 0.90*med181(f)+0.10*part["tabpfn"][f],
 "R3_86med+10p25+4p35": lambda f: 0.86*med181(f)+0.10*part["tabpfn"][f]+0.04*part["tabpfn35"][f],
 "R4_90med+6p25+4p35": lambda f: 0.90*med181(f)+0.06*part["tabpfn"][f]+0.04*part["tabpfn35"][f],
 "R5_84med+10p25+6p35": lambda f: 0.84*med181(f)+0.10*part["tabpfn"][f]+0.06*part["tabpfn35"][f],
 "R6_90med+10pls": lambda f: 0.90*med181(f)+0.10*part["tabpfn_lowskew"][f],
 "R7_90med+5p25+5p35": lambda f: 0.90*med181(f)+0.05*part["tabpfn"][f]+0.05*part["tabpfn35"][f],
 "R8_95med+5p25": lambda f: 0.95*med181(f)+0.05*part["tabpfn"][f],
 "R9_88med+7p25+5p35": lambda f: 0.88*med181(f)+0.07*part["tabpfn"][f]+0.05*part["tabpfn35"][f],
}
rows=[]
for nm,fn in rec.items():
    ab={f:wm(al(fn(f),f),f) for f in FL}
    rows.append((nm,ab))
ref=rows[0][1]
print("\n%-24s %-10s %-10s %-10s | %-8s %-8s %s"%("recipe","dev0","dev1","dev2","mean dS","min dS","per-fold dS"))
out=[]
for nm,ab in rows:
    ds={f:50.0*(ref[f]-ab[f]) for f in FL}
    out.append({"recipe":nm,"abs":{k:float(v) for k,v in ab.items()},"dS":{k:float(v) for k,v in ds.items()},"mean":float(np.mean(list(ds.values()))),"min":float(min(ds.values()))})
    print("%-24s %-10.6f %-10.6f %-10.6f | %+8.4f %+8.4f %s"%(nm,ab["dev0"],ab["dev1"],ab["dev2"],out[-1]["mean"],out[-1]["min"],{k:round(v,4) for k,v in ds.items()}))
best=max([o for o in out if o["min"]>0],key=lambda o:o["min"],default=None)
print("\nbest maximin recipe:",None if not best else (best["recipe"],best["mean"],best["min"]))
json.dump(out,open(r"Z:\research\final_time_sweep.json","w"),indent=1)
print("saved Z:\\research\\final_time_sweep.json")