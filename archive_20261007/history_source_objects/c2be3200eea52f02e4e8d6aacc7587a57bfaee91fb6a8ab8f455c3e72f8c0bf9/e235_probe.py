import numpy as np, json, csv
from pathlib import Path
Z=Path("Z:/"); A=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts")
FL=("dev0","dev1","dev2")
FLS={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
E={}
for f in FL:
    with np.load(str(A/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("valid_idx","pred","parent","truth")}
rec={"dev0":0.03737720901287932,"dev1":0.035537171711422275,"dev2":0.03659322076598513}
print("=== verify E235 artifacts against codex-recorded dev WMAPE ===")
for f in FL:
    e=E[f]; y=e["truth"][:,1]; p=e["pred"][:,1]
    w=float(np.abs(p-y).sum()/np.abs(y).sum())
    print("  %s n=%d wmape_time %.10f recorded %.10f match=%s | idx==fold: %s"%(f,len(y),w,rec[f],abs(w-rec[f])<1e-12,np.array_equal(np.sort(e["valid_idx"]),np.sort(FLS[f]))))
# pool columns
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
def med181(f): return np.median(np.vstack([P141[f],P40[f]]),0)
def poolmean(f): return P141[f].mean(0)
P25={f:np.load(str(Z/"research"/"tabpfn"/("tabpfn_%s.npy"%f))) for f in FL}
def wmf(p,f):
    y=E[f]["truth"][:,1]; return float(np.abs(p-y).sum()/np.abs(y).sum())
print("\n=== perturbations of the E235 column (dS vs E235 itself, + = better) ===")
rows=[]
def ev(name,fn):
    ds={}; amp={}
    for f in FL:
        e=E[f]; base=e["pred"][:,1]; t=fn(f,base)
        ds[f]=50.0*(wmf(base,f)-wmf(t,f)); amp[f]=float(np.abs(t-base).mean())
    mn=min(ds.values())
    rows.append((name,float(np.mean(list(ds.values()))),mn,ds,amp))
    print("%-34s mean %+8.4f min %+8.4f | %s | mean|d|=%.4f%s"%(name,np.mean(list(ds.values())),mn,
        {k:round(v,4) for k,v in ds.items()},np.mean(list(amp.values()))," <=0.02s" if np.mean(list(amp.values()))<=0.02 else ""))
# amplification of the warm correction (level-neutral shape change)
for a in (1.05,1.10,1.15,1.25,1.5):
    ev("amp_correction_x%.2f"%a, lambda f,b,a=a: e_parent_shrink(f,b,a))
def e_parent_shrink(f,b,a):
    pa=E[f]["parent"][:,1]; return pa+a*(b-pa)
for a in (1.05,1.10,1.15,1.25,1.5):
    pa=E[0]["parent"]
    rows_len=None
def _apply(f,b,a):
    pa=E[f]["parent"][:,1]; return pa+a*(b-pa)
for a in (1.05,1.10,1.15,1.25,1.5):
    pass