import numpy as np, os, glob, csv, sys, json
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
from _common import load_all, REPO
SUB=VE.SUB; y=VE.y[SUB]
MS,M6,MEM,MDV,PARTS=VE._build()
rows=list(csv.DictReader(open(REPO/"work/v20y_final_20260926/data/train_samples.csv",encoding="utf-8-sig")))
idx={r["sample_id"]:i for i,r in enumerate(rows)}
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=json.loads((REPO/src).read_text(encoding="utf-8"))["fold"]
T2=0.5*MDV+0.5*M6
base=r"C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\final_steel_selection\inputs\oof_supplement"
def eval_oof(vals,label):
    o=np.full(len(SUB),np.nan)
    pos={i:k for k,i in enumerate(SUB)}
    for ri,v in vals.items():
        if ri in pos: o[pos[ri]]=v
    m=~np.isnan(o)
    if m.sum()==0: print("%-28s no overlap"%label); return
    yv=y[m]; ov=o[m]; t2=T2[m]
    print("%-28s n=%4d  MAE %.4f  (T2loc %.4f, d %+.4f)  corr %.4f" % (label,m.sum(),np.abs(ov-yv).mean(),np.abs(t2-yv).mean(),np.abs(ov-yv).mean()-np.abs(t2-yv).mean(),np.corrcoef(ov-yv,t2-yv)[0,1]))
# Codex1 csv families
for fam in sorted(os.listdir(os.path.join(base,"Codex1"))):
    d=os.path.join(base,"Codex1",fam)
    if not os.path.isdir(d): continue
    vals={}
    for f in ("dev0","dev1","dev2"):
        p=os.path.join(d,"%s_predictions.csv"%f)
        if not os.path.exists(p): continue
        rr=list(csv.DictReader(open(p,encoding="utf-8-sig")))
        cols=rr[0].keys()
        key="sample_id" if "sample_id" in cols else list(cols)[0]
        pc=[c for c in cols if "pred" in c.lower() and "time" in c.lower()]
        if not pc: pc=[c for c in cols if "pred" in c.lower()]
        for r in rr:
            if r[key] in idx: vals[idx[r[key]]]=float(r[pc[0]])
    if vals: eval_oof(vals,"Codex1_"+fam)
# Codex2 npz
for fam in sorted(os.listdir(os.path.join(base,"Codex2"))):
    d=os.path.join(base,"Codex2",fam)
    if not os.path.isdir(d) or not os.path.exists(os.path.join(d,"dev0","prediction.npz")): continue
    vals={}
    for f in ("dev0","dev1","dev2"):
        z=np.load(os.path.join(d,f,"prediction.npz"))
        for k,q in enumerate([str(x) for x in z["query_ids"]]):
            if q in idx: vals[idx[q]]=float(z["prediction"][k])
    eval_oof(vals,"Codex2_"+fam)