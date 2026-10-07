import numpy as np, json, csv
from pathlib import Path
Z=Path("Z:/")
with (Z/"repro_repo/work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig",newline="") as fh:
    Y=np.array([[float(r["tap_iron"]),float(r["tap_time_len"])] for r in csv.DictReader(fh)])
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
FL=("dev0","dev1","dev2"); P=np.load(str(Z/"research"/"iron_w07_oof.npy"))[:,0]
def wm(p,f):
    va=F[f]; return float(np.abs(p[va]-Y[va,0]).sum()/np.abs(Y[va,0]).sum())
inc={f:wm(P,f) for f in FL}
def load_variants():
    d={}
    for q in sorted((Z/"research"/"iron11").glob("i11_*.npy")):
        nm=q.name[4:-4]; body,fold=nm.rsplit("_",1)
        if fold in FL: d.setdefault(body,{})[fold]=np.load(str(q))
    return {k:v for k,v in d.items() if len(v)==3}
V=load_variants()
print("complete honest variants:",sorted(V))
def sweep(preds,label):
    best=None; rows=[]
    for wi in range(1,11):
        w=wi/20.0
        ds={}
        for f in FL:
            va=F[f]; b=P.copy(); b[va]=(1-w)*P[va]+w*preds[f]
            ds[f]=50.0*(inc[f]-wm(b,f))
        mn=min(ds.values()); rows.append((w,float(np.mean(list(ds.values()))),mn,dict(ds)))
        if mn>0 and (best is None or mn>best[2]): best=rows[-1]
    if best is None:
        b=max(rows,key=lambda r:r[2])
        print("%-34s [no all-positive] best-maximin w=%.2f mean %+.4f min %+.4f %s"%(label,b[0],b[1],b[2],{k:round(v,4) for k,v in b[3].items()}))
    else:
        print("%-34s BEST-maximin w=%.2f mean %+.4f min %+.4f  %s"%(label,best[0],best[1],best[2],{k:round(v,4) for k,v in best[3].items()}))
    return best,rows
print("\n--- single variants ---")
for k in sorted(V): sweep(V[k],k)
print("\n--- ensembles ---")
combos={
 "ENS_quant_aligned+small_aligned":("quant_aligned","small_aligned"),
 "ENS_quant_aligned+small_raw":("quant_aligned","small_raw"),
 "ENS_lowskew_raw+quant_aligned":("lowskew_raw","quant_aligned"),
 "ENS_3_aligned":("quant_aligned","small_aligned","lowskew_aligned"),
 "ENS_4_mixed":("quant_aligned","small_aligned","lowskew_aligned","small_raw"),
 "ENS_5_mixed":("quant_aligned","small_aligned","lowskew_aligned","small_raw","lowskew_raw"),
 "ENS_ALL6":tuple(sorted(V)),
}
best_all=None
for lab,ks in combos.items():
    ks=[k for k in ks if k in V]
    if len(ks)<2: continue
    preds={f:np.mean([V[k][f] for k in ks],0) for f in FL}
    bb,_=sweep(preds,"%s(%d)"%(lab,len(ks)))
    if bb and (best_all is None or bb[2]>best_all[1]): best_all=(lab,bb[2],bb[0],bb[1],{k:round(v,4) for k,v in bb[3].items()})
print("\nBEST ENSEMBLE CONFIG:",best_all)
json.dump({k:{f:V[k][f].tolist() for f in FL} for k in V},open(r"Z:\research\iron11_variants.json","w"))
print("saved variant arrays -> Z:\\research\\iron11_variants.json")