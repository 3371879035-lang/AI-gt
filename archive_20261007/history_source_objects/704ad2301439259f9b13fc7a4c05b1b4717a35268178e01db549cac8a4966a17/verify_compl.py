"""Verify the COMPL ticket's real local basis: retrain the candidate on the 3 folds and blend with
the EXACT filtered pool (125 arrays, the RETRAINPOOL ticket basis). No chaining, direct measurement."""
import os, sys, json, glob, time, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FEATS=list(core.ALL_FEATURES)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
def t_of(tag,seed,fold):
    for p in [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"), Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]:
        q=p/("%s__%s__%s.npz"%(tag,seed,fold))
        if q.exists():
            with np.load(q) as z: return z["time"]
    return None
P6={f:np.nanmean(np.stack([t_of("base",s,f) for s in (260927,260928,260931,260932,260933,260934)]),axis=0) for f in FL}
PM6=np.mean([np.abs(P6[f]-y[folds[f],1]).mean() for f in FL])
allarr=[]; filt=[]
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(r"Z:\research"+"\\"+d+r"\pool\*.npz")):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        vals={}; ok=True
        for f in FL:
            q=p.replace("__dev0","__"+f) if "__dev0" in bn else p
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(folds[f]): ok=False;break
            vals[f]=a
        if not ok: continue
        allarr.append(vals)
        m=np.mean([np.abs(vals[f]-y[folds[f],1]).mean() for f in FL])
        if m<=PM6+0.05: filt.append(vals)
print("arrays all=%d filtered=%d (M6=%.4f)"%(len(allarr),len(filt),PM6),flush=True)
PALL={f:np.mean(np.stack([v[f] for v in allarr]),0) for f in FL}
PFIL={f:np.mean(np.stack([v[f] for v in filt]),0) for f in FL}
T2={f:0.5*((2.0*np.load(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))["baseline"][:,1])-np.mean([np.load(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/jobs/champion_expert_%d/prediction.npz"%(f,s)))["raw"][:,1] for s in (260927,260928)],axis=0)) for f in ("dev0","dev1")}
print("pool(all) %.4f | pool(filtered=RESTRAINPOOL basis) %.4f"%(np.mean([np.abs(PALL[f]-y[folds[f],1]).mean() for f in FL]),np.mean([np.abs(PFIL[f]-y[folds[f],1]).mean() for f in FL])),flush=True)
recs=[json.loads(l) for l in (Z/"research"/"dream_rsi_v4"/"ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
g=sorted([r for r in recs if r.get("status")=="ok"],key=lambda r:float(r["reward"]))[0]["genome"]
print("candidate: v4 best (t=25)",flush=True)
for f in FL:
    va=folds[f]; mask=np.ones(len(x),bool); mask[va]=False
    pr,_=D.fit_predict(g,x[mask],y[mask],x[va],seed=340001,feature_names=FEATS)
    P=np.asarray(pr[:,1],float); T=y[va,1]
    line="  %s cand %.4f | poolF %.4f | poolA %.4f"%(f,np.abs(P-T).mean(),np.abs(PFIL[f]-T).mean(),np.abs(PALL[f]-T).mean())
    for w in (0.25,0.5):
        line+=" | w%.2f: F %.4f A %.4f"%(w,np.abs(w*P+(1-w)*PFIL[f]-T).mean(),np.abs(w*P+(1-w)*PALL[f]-T).mean())
    print(line,flush=True)
print("DONE",flush=True)