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
codex={"dev0":0.03737720901287932,"dev1":0.035537171711422275,"dev2":0.03659322076598513}
def wmf(p,f):
    y=Y[F[f],1]; return float(np.abs(p-y).sum()/np.abs(y).sum())
print("%-8s %10s %11s %11s %11s"%("fold","truth_mean","parent_mean","parent_raw","codex_warm"))
for f in FL:
    print("%-8s %10.4f %11.4f %11.6f %11.6f"%(f,Y[F[f],1].mean(),PAR[F[f]].mean(),wmf(PAR[F[f]],f),codex[f]))
def med(f): return np.median(np.vstack([P141[f],P40[f]]),0)
def trm(f,k=0.30):
    S=np.sort(np.vstack([P141[f],P40[f]]),0); return S[int(len(S)*k):len(S)-int(len(S)*k)].mean(0)
def mean141(f): return P141[f].mean(0)
print("\nRAW (no alignment) WMAPE_time   [codex's own numbers are raw]")
for nm,fn in (("POOL141_mean",mean141),("SELF181_median",med),("SELF181_trim0.30",trm)):
    w={f:wmf(fn(f),f) for f in FL}
    print("  %-16s %s  mean %.6f  (best fold-compare vs codex: %s)"%(nm,{k:round(v,6) for k,v in w.items()},np.mean(list(w.values())),
          {f:round(w[f]-codex[f],6) for f in FL}))
print("\nALIGNED to parent fold mean (deployment analog), dS vs POOL141_mean:")
ref=None
for nm,fn in (("POOL141_mean",mean141),("SELF181_median",med),("SELF181_trim0.30",trm)):
    w={}
    for f in FL:
        p=fn(f); p=p-(p.mean()-PAR[F[f]].mean()); w[f]=wmf(p,f)
    if ref is None: ref=dict(w)
    ds={f:50.0*(ref[f]-w[f]) for f in FL}
    print("  %-16s abs %s | dS %s  mean %+.4f min %+.4f"%(nm,{k:round(v,6) for k,v in w.items()},{k:round(v,4) for k,v in ds.items()},np.mean(list(ds.values())),min(ds.values())))