import numpy as np, json, csv
from pathlib import Path
Z=Path("Z:/")
with (Z/"repro_repo/work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig",newline="") as fh:
    Y=np.array([[float(r["tap_iron"]),float(r["tap_time_len"])] for r in csv.DictReader(fh)])
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
P=np.load(str(Z/"research/iron_w07_oof.npy"))[:,0]
def wm(pred,f):
    va=FOLDS[f]; return float(np.abs(pred[va]-Y[va,0]).sum()/np.abs(Y[va,0]).sum())
inc={f:wm(P,f) for f in FOLDS}
print("INC w07 iron WMAPE:",{f:round(inc[f],6) for f in FOLDS},"mean %.6f"%np.mean(list(inc.values())))
def tmpl(bn):
    if any(("dev%d"%i) in bn for i in range(3)):
        return bn.replace("dev0","{f}").replace("dev1","{f}").replace("dev2","{f}")
    if "dev" in bn: return bn.replace("dev","{f}")
    return None
cands=[]; seen=set()
for dd in sorted(Z.joinpath("research").iterdir()):
    if not dd.is_dir(): continue
    for q in sorted(dd.glob("*.npy")):
        t=tmpl(q.name)
        if not t: continue
        key=dd.name+"/"+t
        if key in seen: continue
        fs={}
        for f in FOLDS:
            p=dd/t.format(f=f)
            if p.exists(): fs[f]=np.load(str(p))
        if len(fs)==3 and all(np.asarray(v).shape==(len(FOLDS[f]),) for f,v in fs.items()):
            seen.add(key); cands.append((key,fs))
print("candidates:",len(cands))
res=[]
for nm,fs in cands:
    def sweep(align):
        cbest=None; mbest=None
        for wi in range(0,11):
            w=wi/10.0; ds={}
            for f in FOLDS:
                va=FOLDS[f]; c=np.asarray(fs[f],float)
                if align: c=c-c.mean()+P[va].mean()
                b=P.copy(); b[va]=(1-w)*P[va]+w*c
                ds[f]=50.0*(inc[f]-wm(b,f))
            m=float(np.mean(list(ds.values())))
            if mbest is None or m>mbest[1]: mbest=(w,m,dict(ds))
            if all(x>0 for x in ds.values()) and (cbest is None or m>cbest[1]): cbest=(w,m,dict(ds))
        return cbest,mbest
    c_raw,m_raw=sweep(False); c_al,m_al=sweep(True)
    res.append((nm,c_raw,m_raw,c_al,m_al))
res.sort(key=lambda r:-(r[3][1] if r[3] else -9))
print("\n%-40s %-30s %-30s"%("candidate","RAW (w,dS,consistent)","ALIGNED (w,dS,consistent)"))
for nm,c_raw,m_raw,c_al,m_al in res:
    fr="%.1f %+.4f %s"%(c_raw[0],c_raw[1],"YES") if c_raw else "%.1f %+.4f no"%(m_raw[0],m_raw[1])
    fa="%.1f %+.4f %s"%(c_al[0],c_al[1],"YES") if c_al else "%.1f %+.4f no"%(m_al[0],m_al[1])
    print("%-40s %-30s %-30s"%(nm,fr,fa))
json.dump([{"cand":r[0],"raw_consistent":None if not r[1] else {"w":r[1][0],"dS":r[1][1],"per_fold":r[1][2]},
           "raw_best":{k:(float(v) if not isinstance(v,dict) else v) for k,v in zip(("w","dS","per_fold"),r[2])},
           "aligned_consistent":None if not r[3] else {"w":r[3][0],"dS":r[3][1],"per_fold":r[3][2]},
           "aligned_best":{k:(float(v) if not isinstance(v,dict) else v) for k,v in zip(("w","dS","per_fold"),r[4])}} for r in res],
          open(r"Z:\research\iron_blend_results.json","w"),indent=1,default=float)
print("\nsaved -> Z:\\research\\iron_blend_results.json")