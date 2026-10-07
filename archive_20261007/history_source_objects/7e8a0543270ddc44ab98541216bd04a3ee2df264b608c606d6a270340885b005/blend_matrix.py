import sys, os, json, glob, importlib.util, itertools
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
mine={f:[] for f in FL}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        ok=True; v={}
        for f in FL:
            q=os.path.join(os.path.dirname(p),"%s__%s__%s.npz"%(tag,seed,f))
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(folds[f]): ok=False;break
            v[f]=a
        if ok and os.path.exists(str(Z/"research"/d/("pred_%s_%s_full.npz"%(tag,seed)))):
            for f in FL: mine[f].append(v[f])
Q={f:np.mean(np.stack(mine[f]),0) for f in FL}
ext={}
for nm,pat in (("tabpfn", "tabpfn_%s.npy"),("lowskew","tabpfn_lowskew_%s.npy"),("tabicl","tabicl_%s.npy"),("tabdpt","tabdpt_%s.npy")):
    got={}
    for f in ("dev1","dev2"):
        p=Z/"research"/"tabpfn"/(pat%f)
        if p.exists(): got[f]=np.load(str(p))
    if len(got)==2: ext[nm]=got
print("可用外部伙伴:",list(ext),flush=True)
def gain(vec_by_fold, weights, f):
    # weights: dict partner->weight, pool gets 1-sum
    T=Y[folds[f],1]; pred=Q[f]*weights.get("_pool",1.0)
    for nm,w in weights.items():
        if nm=="_pool" or w==0: continue
        pred=pred+w*ext[nm][f]
    return float(np.abs(pred-T).mean())-float(np.abs(Q[f]-T).mean())
print("\n=== 单伙伴 · 固定权重 · 两折同时为正 ===",flush=True)
rows=[]
for nm in ext:
    for w in np.arange(0.02,0.31,0.02):
        g1=gain(None,{"_pool":1-w, nm:w},"dev1"); g2=gain(None,{"_pool":1-w, nm:w},"dev2")
        rows.append((nm,round(w,2),g1,g2))
        if g1<0 and g2<0: print("  %-8s w=%.2f  dev1 %+.4f  dev2 %+.4f  ✅两折为正"%(nm,w,g1,g2),flush=True)
print("  (未列出的组合至少一折不为负)",flush=True)
print("\n=== 两伙伴组合（池 + 两个外部）===",flush=True)
names=list(ext)
for a,b in itertools.combinations(names,2):
    for wa in (0.05,0.10,0.15):
        for wb in (0.05,0.10,0.15):
            if wa+wb>0.35: continue
            g1=gain(None,{"_pool":1-wa-wb,a:wa,b:wb},"dev1"); g2=gain(None,{"_pool":1-wa-wb,a:wa,b:wb},"dev2")
            if g1<0 and g2<0: print("  %s %.2f + %s %.2f -> dev1 %+.4f dev2 %+.4f ✅"%(a,wa,b,wb,g1,g2),flush=True)
print("DONE",flush=True)