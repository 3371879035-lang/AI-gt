import numpy as np, json
from pathlib import Path
Z=Path("Z:/")
with (Z/"repro_repo/work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig",newline="") as fh:
    Y=np.array([[float(r["tap_iron"]),float(r["tap_time_len"])] for r in csv.DictReader(fh)]) if False else None
import csv
with (Z/"repro_repo/work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig",newline="") as fh:
    Y=np.array([[float(r["tap_iron"]),float(r["tap_time_len"])] for r in csv.DictReader(fh)])
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
FL=("dev1","dev2")
P=np.load(str(Z/"research"/"pool141_dev.npz")); POOL={f:P[f] for f in FL}
INC=np.load(str(Z/"research"/"iron_w07_oof.npy"))[:,1]
def trim(M,q=0.15):
    S=np.sort(M,0); k=int(len(S)*q); return S[k:len(S)-k].mean(0)
BASE={f:trim(POOL[f]) for f in FL}
TAB=Z/"research"/"tabpfn"; partners={}
for q in sorted(TAB.glob("*_dev1.npy")):
    nm=q.name[:-len("_dev1.npy")]; d={}
    if not all((TAB/("%s_%s.npy"%(nm,f))).exists() for f in FL): continue
    for f in FL: d[f]=np.load(str(TAB/("%s_%s.npy"%(nm,f))))
    fz=np.load(str(TAB/("%s_full.npy"%nm))) if (TAB/("%s_full.npy"%nm)).exists() else None
    if all(len(d[f])==len(FOLDS[f]) for f in FL): partners[nm]=(d,fz)
DEP=[nm for nm,(d,fz) in partners.items() if fz is not None]
print("deployable partners (dev1,dev2,full):",DEP)
print("dev-only partners:",[nm for nm in partners if nm not in DEP])
def tva(f): return Y[FOLDS[f],1]
def wmape_f(p,f):
    va=FOLDS[f]; return float(np.abs(p-tva(f)).sum()/np.abs(tva(f)).sum())
def wmape_aligned(p,f):
    q=p-(p.mean()-INC[FOLDS[f]].mean()); return wmape_f(q,f)
def build(mix):
    out={f:np.zeros(len(FOLDS[f])) for f in FL}
    for nm,w in mix.items():
        for f in FL: out[f]=out[f]+w*(BASE[f] if nm=="base" else partners[nm][0][f])
    return out
DUO={f:0.86*BASE[f]+0.10*partners["tabpfn"][0][f]+0.04*partners["tabpfn35"][0][f] for f in FL}
REF=wmape_aligned
def ds_vs_ref(blend,ref):
    return {f:50.0*(REF(ref[f],f)-REF(blend[f],f)) for f in FL}
duo_ds=ds_vs_ref(DUO,{f:BASE[f] for f in FL})
print("\nDUO141 vs trim15-base, per-fold dS:",{f:round(duo_ds[f],4) for f in FL},"mean %+.4f"%np.mean(list(duo_ds.values())))
base_abs={f:round(REF(BASE[f],f),6) for f in FL}
print("abs aligned WMAPE_time (base/DUO):",{f:(base_abs[f],round(REF(DUO[f],f),6)) for f in FL})
# greedy maximin over deployable partners
mix={"base":1.0}; hist=[]; best=0.0
for step in range(14):
    cands=[]
    for nm in DEP:
        for dw in (0.02,0.04,0.06,0.08,0.10,0.12,0.15):
            m=dict(mix); m[nm]=m.get(nm,0.0)+dw; tot=sum(m.values()); m={k:v/tot for k,v in m.items()}
            s=ds_vs_ref(build(m),DUO)
            cands.append((min(s.values()),float(np.mean(list(s.values()))),nm,dw,dict(s),m))
    cands.sort(reverse=True)
    if not cands or cands[0][0]<=best: break
    best,nm,dw,s,m=[cands[0][i] for i in (0,2,3,4,5)]
    mix=m; hist.append((nm,dw,s))
    print("STEP %d: +%s %.2f -> %s min %+.4f"%(step+1,nm,dw,{k:round(v,4) for k,v in s.items()},best))
print("\nFINAL mix:",{k:round(v,4) for k,v in mix.items()})
print("FINAL per-fold dS vs DUO141:",{k:round(v,4) for k,v in (hist[-1][2] if hist else duo_ds).items()})
json.dump({"mix":{k:float(v) for k,v in mix.items()},"vs_duo":{k:float(v) for k,v in (hist[-1][2] if hist else duo_ds).items()},
           "duo_vs_base":{k:float(v) for k,v in duo_ds.items()},"deployable":DEP,
           "history":[[h[0],float(h[1]),{k:float(v) for k,v in h[2].items()}] for h in hist]},
          open(r"Z:\research\time_blend2.json","w"),indent=1)
print("saved Z:\\research\\time_blend2.json")