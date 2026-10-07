"""Last structural axis: spout-specialist routing + multi-task (iron+time) training,
judged by COMPLEMENTARITY to the incumbent pool (blend reward), not solo accuracy."""
import os, sys, json, time, glob, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np, csv
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"; OUT=Z/"research"/"dream_rsi_v5"; OUT.mkdir(parents=True,exist_ok=True)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FEATS=list(core.ALL_FEATURES)
sp=tr["spout_no"].to_numpy(int) if "spout_no" in tr.columns else None
rows=list(csv.DictReader(open(DATA/"train_samples.csv",encoding="utf-8-sig"))); sp=np.array([int(r["spout_no"]) for r in rows])
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
keep=[]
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
        if ok: keep.append(vals)
POOL={f:np.mean(np.stack([v[f] for v in keep]),0) for f in FL}
# genomes: v3 best, v4 best, and two controls
recs3=[json.loads(l) for l in (Z/"research"/"dream_rsi_v3"/"ledger31.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
recs4=[json.loads(l) for l in (Z/"research"/"dream_rsi_v4"/"ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
g3=sorted([r for r in recs3 if float(r.get("reward",9.9))<9.0],key=lambda r:float(r["reward"]))[0]["genome"]
g4=sorted([r for r in recs4 if r.get("status")=="ok"],key=lambda r:float(r["reward"]))[0]["genome"]
BASE=json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
CANDS=[("v3best",g3),("v4best",g4),("base",{k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()})]
def ev(cfg, mode, seed=340001):
    solo=[]; corr=[]; bl={0.25:[],0.5:[],0.75:[]}
    for f in FL:
        va=folds[f]; mask=np.ones(len(x),bool); mask[va]=False
        P=np.full(len(va),np.nan)
        try:
            if mode=="spout":
                for s in (1,2):
                    m_tr=mask&(sp==s); m_va=sp[va]==s
                    if m_tr.sum()<50 or m_va.sum()<10: continue
                    pr,_=D.fit_predict(cfg,x[m_tr],y[m_tr],x[va[m_va]],seed=seed,feature_names=FEATS)
                    P[np.where(m_va)[0]]=np.asarray(pr[:,1],float)
            elif mode=="both":
                c2=dict(cfg); c2["target_scope"]="both"
                pr,_=D.fit_predict(c2,x[mask],y[mask],x[va],seed=seed,feature_names=FEATS)
                P=np.asarray(pr[:,1],float)
            else:
                pr,_=D.fit_predict(cfg,x[mask],y[mask],x[va],seed=seed,feature_names=FEATS)
                P=np.asarray(pr[:,1],float)
        except Exception as e:
            return None,str(e)[:60]
        T=y[va,1]; Q=POOL[f]
        if not np.isfinite(P).all(): return None,"nan"
        solo.append(float(np.abs(P-T).mean())); corr.append(float(np.corrcoef(P-T,Q-T)[0,1]))
        for w in bl: bl[w].append(float(np.abs(w*P+(1-w)*Q-T).mean()))
    return {"solo":float(np.mean(solo)),"corr":float(np.mean(corr)),"blend":{w:float(np.mean(v)) for w,v in bl.items()},"per_fold_blend":{w:[round(t,4) for t in v] for w,v in bl.items()}},None
P0={f:float(np.abs(POOL[f]-y[folds[f],1]).mean()) for f in FL}; pm=float(np.mean(list(P0.values())))
print("pool mean %.4f"%pm,flush=True)
res={}
for name,g in CANDS:
    for mode in ("solo","spout","both"):
        t0=time.time(); r,err=ev(g,mode)
        if r is None: print("%-8s %-6s FAILED %s"%(name,mode,err),flush=True); continue
        bestw=min(r["blend"],key=lambda w:r["blend"][w]); gain=r["blend"][bestw]-pm
        res["%s_%s"%(name,mode)]={"solo":r["solo"],"corr":r["corr"],"bestw":bestw,"gain":gain,"per_fold":r["per_fold_blend"][bestw]}
        print("%-8s %-6s solo %.4f corr %.4f | best w=%.2f blend %.4f  GAIN %+.4f (%s) [%.0fs]"%(
            name,mode,r["solo"],r["corr"],bestw,r["blend"][bestw],gain,r["per_fold_blend"][bestw],time.time()-t0),flush=True)
json.dump(res,open(OUT/"struct_axis.json","w"),indent=1)
print("DONE",flush=True)