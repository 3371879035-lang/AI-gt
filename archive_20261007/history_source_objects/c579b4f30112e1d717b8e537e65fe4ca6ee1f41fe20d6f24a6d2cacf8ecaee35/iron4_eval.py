import numpy as np, json, importlib.util, sys
from pathlib import Path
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
P={}
def get(name,path):
    a={}
    for f in ("dev0","dev1","dev2"):
        p=Path(path%(f))
        if p.exists(): a[f]=np.load(str(p))
    if a: P[name]=a
get("lowskew","Z:/research/iron3/iron_lowskew_%s.npy")
get("log","Z:/research/iron4/iron_log_%s.npy")
get("small","Z:/research/iron4/iron_small_%s.npy")
get("quant","Z:/research/iron4/iron_quant_%s.npy")
print("可用：",{k:sorted(v) for k,v in P.items()},flush=True)
def mae(f,p): return float(np.abs(p-Y[FOLDS[f],0]).mean())
def wm(f,p): return float(np.abs(p-Y[FOLDS[f],0]).sum()/np.abs(Y[FOLDS[f],0]).sum())
combos=[("lowskew",["lowskew"]),("log",["log"]),("small",["small"]),("quant",["quant"]),
        ("ls+log",["lowskew","log"]),("ls+small",["lowskew","small"]),("ls+small+quant",["lowskew","small","quant"]),
        ("ls+small+quant+log",["lowskew","small","quant","log"])]
print("\n%-22s %8s %8s %8s | %8s %10s | %10s"%("iron 配置","dev0","dev1","dev2","MAE均值","W_iron均值","S_local(time=best)"),flush=True)
# best time column (dev1/dev2 only for TabPFN parts) - report iron-only; S_local on dev1 where all exist
best=None
for nm,ms in combos:
    if not all(all(f in P[m] for f in ("dev0","dev1","dev2")) for m in ms): print("%-22s (缺折)"%nm); continue
    pred={f:np.mean(np.stack([P[m][f] for m in ms]),0) for f in ("dev0","dev1","dev2")}
    maes=[mae(f,pred[f]) for f in ("dev0","dev1","dev2")]
    wms=[wm(f,pred[f]) for f in ("dev0","dev1","dev2")]
    print("%-22s %8.4f %8.4f %8.4f | %8.4f %10.6f"%(nm,maes[0],maes[1],maes[2],np.mean(maes),np.mean(wms)),flush=True)
    if best is None or np.mean(maes)<best[0]: best=(np.mean(maes),nm,pred)
print("\n最佳铁列（绝对 MAE 均值）: %s %.4f"%(best[1],best[0]),flush=True)
np.save(str(Z/"research"/"iron4"/"best_iron_dev1.npy"), best[2]["dev1"])
np.save(str(Z/"research"/"iron4"/"best_iron_dev0.npy"), best[2]["dev0"])
np.save(str(Z/"research"/"iron4"/"best_iron_dev2.npy"), best[2]["dev2"])
# 本地官方分（dev1，最优铁列 + 最优时长列）
f="dev1"; va=FOLDS[f]; yi,yt=Y[va,0],Y[va,1]
import glob, os
oof=[]
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        q=os.path.join(os.path.dirname(p),"%s__%s__%s.npz"%(tag,seed,f))
        if os.path.exists(q):
            a=np.load(q)["time"]
            if len(a)==len(va): oof.append(a)
A=np.stack(oof); S=np.sort(A,0); k=int(len(A)*0.15); P_trim=S[k:len(A)-k].mean(0)
p25=np.load(str(Z/"research"/"tabpfn"/"tabpfn_dev1.npy")); p35=np.load(str(Z/"research"/"tabpfn"/"tabpfn35_dev1.npy"))
T_best=0.86*P_trim+0.10*p25+0.04*p35
B=np.load(str(Z/"repro_repo"/"work/agent_dream_20260927_v4/evidence/r19b/dev1/MATCHED.npz"))["baseline"]
def S(ir,tm): 
    wi=float(np.abs(ir-yi).sum()/np.abs(yi).sum()); wt=float(np.abs(tm-yt).sum()/np.abs(yt).sum())
    return 100*(1-0.5*wi-0.5*wt),wi,wt
for nm,ir,tm in (("T2loc(基线time)+代理冠军iron",B[:,0],B[:,1]),("最优iron+代理冠军time",best[2]["dev1"],B[:,1]),
                 ("代理冠军iron+最优time",B[:,0],T_best),("最优iron+最优time（两列同改）",best[2]["dev1"],T_best)):
    s,wi,wt=S(ir,tm); print("  %-34s S_local %.4f (W_iron %.6f | W_time %.6f)"%(nm,s,wi,wt),flush=True)
print("DONE",flush=True)