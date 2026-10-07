"""Local official-formula score: S = 100*(1 - 0.5*WMAPE_iron - 0.5*WMAPE_time) computed on the 2065 dev rows."""
import sys, os, glob, json, importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"tabpfn"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
SUB=np.concatenate([FOLDS[f] for f in FL]); pos={f:np.arange(len(FOLDS[f])) for f in FL}
def wmape(pred,target): return float(np.abs(pred-target).sum()/np.abs(target).sum())
# ---- incumbent iron proxy (champion reference OOF) and T2loc time proxy
IR={}; TT={}
for f in FL:
    if f=="dev2":
        p=Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
        with np.load(p) as z: b=z["pred"]
    else:
        with np.load(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f)) as z: b=z["baseline"]
    IR[f]=b[:,0]; TT[f]=b[:,1]
def concat(arrs): return np.concatenate([arrs[f] for f in FL])
def score(time_col, iron_col=None):
    i=concat(IR) if iron_col is None else iron_col
    t=time_col
    yi=np.concatenate([Y[FOLDS[f],0] for f in FL]); yt=np.concatenate([Y[FOLDS[f],1] for f in FL])
    wi=wmape(i,yi); wt=wmape(t,yt)
    return 100*(1-0.5*wi-0.5*wt), wi, wt
base_s,wi0,wt0=score(concat(TT))
print("基准(T2loc + 冠军铁列代理): S_local = %.4f   (WMAPE_iron %.6f | WMAPE_time %.6f)"%(base_s,wi0,wt0),flush=True)
print("  注意：本地 WMAPE 与官方口径的差别只在'行集合不同'，公式完全一致。\n",flush=True)
# ---- pool OOF (423 arrays)
oof={f:[] for f in FL}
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
            if len(a)!=len(FOLDS[f]): ok=False;break
            v[f]=a
        if ok and os.path.exists(str(Z/"research"/d/("pred_%s_%s_full.npz"%(tag,seed)))):
            for f in FL: oof[f].append(v[f])
Po={f:np.mean(np.stack(oof[f]),0) for f in FL}
def trim(f,q=0.15):
    A=np.sort(np.stack(oof[f]),0); k=int(len(A)*q); return A[k:len(A)-k].mean(0)
Pt={f:trim(f,0.15) for f in FL}
rows=[("T2loc(基准)",concat(TT))]
rows.append(("POOL(141 专家均值)",concat(Po)))
rows.append(("TRIMPOOL(截尾15%)",concat(Pt)))
for w,name in ((0.75,"W75"),(0.5,"HALF"),(0.25,"W25")):
    rows.append((name,concat({f:w*TT[f]+(1-w)*Po[f] for f in FL})))
tp={f:np.load(str(OUT/("tabpfn_%s.npy"%f))) for f in ("dev1","dev2")}
t35={f:np.load(str(OUT/("tabpfn35_%s.npy"%f))) for f in ("dev1","dev2")}
print("%-22s %10s %12s %12s"%("本地官方等效分（dev 2065 行）","S_local","WMAPE_iron","WMAPE_time"),flush=True)
for nm,col in rows:
    s,wi,wt=score(col)
    print("%-22s %10.4f %12.6f %12.6f   Δ=%+.4f"%(nm,s,wi,wt,s-base_s),flush=True)
print("\n（仅 dev1+dev2 两折、含 TabPFN 的票）",flush=True)
sub=np.concatenate([FOLDS[f] for f in ("dev1","dev2")])
def score2(t25,t35,w25,w35):
    out={}
    for f in ("dev1","dev2"):
        out[f]=(1-w25-w35)*Pt[f]+w25*tp[f]+w35*t35[f]
    t=np.concatenate([out[f] for f in ("dev1","dev2")])
    yi=np.concatenate([Y[FOLDS[f],0] for f in ("dev1","dev2")]); yt=np.concatenate([Y[FOLDS[f],1] for f in ("dev1","dev2")])
    i=np.concatenate([IR[f] for f in ("dev1","dev2")])
    return 100*(1-0.5*wmape(i,yi)-0.5*wmape(t,yt))
base2=score2(tp,t35,0,0)
for w25,w35,nm in ((0.12,0.0,"TABPFN_TRIMPOOL_W12"),(0.10,0.04,"TABPFN_DUO_TRIMPOOL")):
    s=score2(tp,t35,w25,w35)
    print("%-22s %10.4f  Δ=%+.4f"%(nm,s,s-base2),flush=True)
print("DONE",flush=True)