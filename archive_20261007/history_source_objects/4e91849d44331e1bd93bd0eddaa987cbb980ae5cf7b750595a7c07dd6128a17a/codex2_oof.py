import numpy as np, os, glob, csv, sys
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
from _common import load_all, REPO
SUB=VE.SUB; y=VE.y[SUB]
MS,M6,MEM,MDV,PARTS=VE._build()
rows=list(csv.DictReader(open(REPO/"work/v20y_final_20260926/data/train_samples.csv",encoding="utf-8-sig")))
sid=[r["sample_id"] for r in rows]; idx={s:i for i,s in enumerate(sid)}
base=r"C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\final_steel_selection\inputs\oof_supplement"
# our pool (recompute quickly from disk)
B=r"Z:\research"; BEST={}
FL=("dev0","dev1","dev2")
folds={}
import json
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=json.loads((REPO/src).read_text(encoding="utf-8"))["fold"]
FO={f:np.asarray(folds[f]["valid"]) for f in FL}
def fa_arr(vals):
    o=np.zeros(len(SUB))
    pos={i:k for k,i in enumerate(SUB)}
    ok=True
    cnt=0
    for i,v in vals.items():
        if i in pos: o[pos[i]]=v; cnt+=1
    return o,cnt
# build pool array
A=[]
for p in sorted(glob.glob(B+"\\*pool*\\pool\\*.npz"))+sorted(glob.glob(B+"\\newpool2\\pool\\*.npz"))+sorted(glob.glob(B+"\\newpool4\\pool\\*.npz")):
    bn=os.path.basename(p)
    if "__" not in bn: continue
    d=bn.split("__"); tag=d[0]; seed=d[1]
    vals={}
    for f in FL:
        q=os.path.join(os.path.dirname(p),"%s__%s__%s.npz"%(tag,seed,f))
        if not os.path.exists(q): vals=None;break
        z=np.load(q)["time"]
        if len(z)!=len(FO[f]): vals=None;break
        for k,ri in enumerate(FO[f]): vals[ri]=z[k]
    if vals: A.append(fa_arr(vals)[0])
POOL=np.mean(np.stack(A),0)
print("pool arrays=%d  MAE %.4f" % (len(A),np.abs(POOL-y).mean()))
print("\n=== Codex2 families (aligned by query_ids) ===")
print("%-26s %8s %8s %8s %10s %10s" % ("family","MAE","corr(M6)","corr(pool)","best w vs pool","gain"))
for fam in sorted(os.listdir(os.path.join(base,"Codex2"))):
    d=os.path.join(base,"Codex2",fam)
    if not os.path.isdir(d) or not os.path.exists(os.path.join(d,"dev0","prediction.npz")): continue
    vals={}; ok=True
    for f in FL:
        p=os.path.join(d,f,"prediction.npz")
        if not os.path.exists(p): ok=False;break
        z=np.load(p); pred=z["prediction"]; qids=[str(x) for x in z["query_ids"]]
        for k,q in enumerate(qids):
            if q in idx: vals[idx[q]]=pred[k]
    if not ok: print("%-26s (missing)"%fam); continue
    P,got=fa_arr(vals)
    mae=np.abs(P-y).mean(); c6=np.corrcoef(P-y,M6-y)[0,1]; cp=np.corrcoef(P-y,POOL-y)[0,1]
    best=(9e9,None)
    for w in np.arange(0,1.001,0.05):
        v=np.abs(w*POOL+(1-w)*P-y).mean()
        if v<best[0]: best=(v,w)
    print("%-26s %8.4f %8.4f %8.4f %10.2f %+10.4f  (n=%d)" % (fam,mae,c6,cp,best[1],best[0]-np.abs(POOL-y).mean(),got))