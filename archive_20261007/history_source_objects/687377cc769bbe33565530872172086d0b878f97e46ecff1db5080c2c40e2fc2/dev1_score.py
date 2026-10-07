import sys, os, glob, json, importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
f="dev1"
va=np.asarray(json.loads((Z/"repro_repo"/"work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json").read_text(encoding="utf-8"))["fold"]["valid"])
yi,yt=Y[va,0],Y[va,1]
B=np.load(str(Z/"repro_repo"/"work/agent_dream_20260927_v4/evidence/r19b/dev1/MATCHED.npz"))["baseline"]
CH,T2=B[:,0],B[:,1]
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
p_ls=np.load(str(Z/"research"/"iron3"/"iron_lowskew_dev1.npy"))
try: ls_plus=np.load(str(Z/"research"/"xiron"/"lowskew_plus_time_dev1.npy"))
except Exception: ls_plus=None
def wm(p,t): return float(np.abs(p-t).sum()/np.abs(t).sum())
def S(ir,tm):
    wi,wt=wm(ir,yi),wm(tm,yt); return 100*(1-0.5*wi-0.5*wt),wi,wt
rows=[("基线（代理冠军铁列 + T2loc）",CH,T2),
      ("① 只改 time",CH,T_best),
      ("② 只改 iron（0.7*冠军+0.3*lowskew）",0.7*CH+0.3*p_ls,T2)]
if ls_plus is not None: rows.append(("③ iron+time 同改（0.7*冠军+0.3*跨目标iron）",0.7*CH+0.3*ls_plus,T_best))
print("dev1（%d 行）本地官方公式分  S=100(1-0.5*W_iron-0.5*W_time)"%len(va),flush=True)
s0=None
for nm,ir,tm in rows:
    s,wi,wt=S(ir,tm)
    if s0 is None: s0=s
    print("  %-40s S_local %.4f  W_iron %.6f  W_time %.6f  Δ=%+.4f"%(nm,s,wi,wt,s-s0),flush=True)
print("DONE",flush=True)