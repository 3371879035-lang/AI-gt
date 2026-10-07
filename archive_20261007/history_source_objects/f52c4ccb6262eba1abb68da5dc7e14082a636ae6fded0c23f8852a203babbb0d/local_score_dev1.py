import sys, os, glob, json, importlib.util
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
f="dev1"; va=FOLDS[f]; yi=Y[va,0]; yt=Y[va,1]
IR=Z/"research"/"iron2"; IR3=Z/"research"/"iron3"; XI=Z/"research"/"xiron"
CH=np.load(str(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f)))["baseline"][:,0]
T2=np.load(str(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f)))["baseline"][:,1]
# time: trim pool + 10% pfn2.5 + 4% pfn3.5 (dev1 OOF)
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
# spout-aware baseline time = T2 (champion reference time proxy)
p25=np.load(str(Z/"research"/"tabpfn"/("tabpfn_%s.npy"%f))); p35=np.load(str(Z/"research"/"tabpfn"/("tabpfn35_%s.npy"%f)))
T_best=(1-0.10-0.04)*P_trim+0.10*p25+0.04*p35
# iron: champion + 0.30*(lowskew+time-feature) if available
p_ls=np.load(str(IR3/("iron_lowskew_%s.npy"%f)))
try: ls_plus=np.load(str(XI/("lowskew_plus_time_%s.npy"%f)))
except Exception: ls_plus=None
def wm(p,t): return float(np.abs(p-t).sum()/np.abs(t).sum())
def S(ir, tm): 
    wi, wt = wm(ir,yi), wm(tm,yt); return 100*(1-0.5*wi-0.5*wt), wi, wt
print("dev1（%d 行）本地官方公式分："%len(va),flush=True)
for nm,ir,tm in (("基线: 代理冠军铁列 + T2loc",CH,T2),
                 ("① 只改 time（trim池+2.5@10%+3.5@4%）",CH,T_best),
                 ("② 只改 iron（冠军+0.30×lowskew）",None,None),
                 ("③ iron+time 同时改",None,T_best)):
    if ir is None:
        if nm.startswith("②"): ir=CH+0.30*p_ls
        else: ir=(CH+0.30*ls_plus) if ls_plus is not None else CH
    s,wi,wt=S(ir,tm)
    print("  %-38s S_local %.4f  (W_iron %.6f | W_time %.6f)"%(nm,s,wi,wt),flush=True)