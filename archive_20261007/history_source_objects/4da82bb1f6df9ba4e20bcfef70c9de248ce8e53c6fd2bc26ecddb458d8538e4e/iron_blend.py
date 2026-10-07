"""Iron: can TabPFN IMPROVE the champion column? Blend champion(proxy) + TabPFN, cross-fold validated."""
import sys, os, json, importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2"); IR=Z/"research"/"iron2"
CH={}; TP={}; CB={}
for f in FL:
    p=(Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz") if f=="dev2" \
      else (Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))
    with np.load(p) as z: CH[f]=(z["pred"] if f=="dev2" else z["baseline"])[:,0]
    TP[f]=np.load(str(IR/("tp_%s.npy"%f))); CB[f]=np.load(str(IR/("cb_%s.npy"%f))).mean(0)
def mae(f,p): return float(np.abs(p-Y[FOLDS[f],0]).mean())
print("基准: 冠军 %.4f | TabPFN %.4f | CB池 %.4f"%(np.mean([mae(f,CH[f]) for f in FL]),np.mean([mae(f,TP[f]) for f in FL]),np.mean([mae(f,CB[f]) for f in FL])),flush=True)
print("\n=== 冠军 + w*TabPFN（每折）===",flush=True)
best_w=None
for w in np.arange(0,0.65,0.05):
    g=[mae(f,(1-w)*CH[f]+w*TP[f])-mae(f,CH[f]) for f in FL]
    tag="✅三折全为负" if all(x<0 for x in g) else ""
    print("  w=%.2f: dev0 %+.3f dev1 %+.3f dev2 %+.3f %s"%(w,g[0],g[1],g[2],tag),flush=True)
    if all(x<0 for x in g) and (best_w is None or sum(g)<best_w[0]): best_w=(sum(g),round(w,2),g)
print("\n=== 跨折：在 A 定 w、在 B/C 评估 ===",flush=True)
for sel in FL:
    eva=[x for x in FL if x!=sel]
    best=None
    for w in np.arange(0,0.65,0.05):
        g=mae(sel,(1-w)*CH[sel]+w*TP[sel])
        if best is None or g<best[0]: best=(g,round(w,2))
    w=best[1]
    out=[mae(f,(1-w)*CH[f]+w*TP[f])-mae(f,CH[f]) for f in eva]
    print("  在 %s 选 w=%.2f -> %s: %s"%(sel,w,eva,["%+.3f"%x for x in out]),flush=True)
print("DONE",flush=True)