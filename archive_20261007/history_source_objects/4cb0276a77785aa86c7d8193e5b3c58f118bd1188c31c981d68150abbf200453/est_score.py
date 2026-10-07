import numpy as np, json, glob, os, sys, importlib.util
from pathlib import Path
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
def S(f,ir,tm):
    yi,yt=Y[FOLDS[f],0],Y[FOLDS[f],1]
    wi=float(np.abs(ir-yi).sum()/np.abs(yi).sum()); wt=float(np.abs(tm-yt).sum()/np.abs(yt).sum())
    return 100*(1-0.5*wi-0.5*wt),wi,wt
res={}
for f in ("dev1","dev2"):
    va=FOLDS[f]
    bp=(Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz") if f=="dev2" else (Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))
    with np.load(str(bp)) as zz: b=zz["pred"] if f=="dev2" else zz["baseline"]
    # our best time column per fold
    oof=[]
    for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
        for q in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
            bn=os.path.basename(q)
            if "__" not in bn: continue
            tag,seed=bn.split("__")[0],bn.split("__")[1]
            w=os.path.join(os.path.dirname(q),"%s__%s__%s.npz"%(tag,seed,f))
            if os.path.exists(w):
                a=np.load(w)["time"]
                if len(a)==len(va): oof.append(a)
    A=np.stack(oof); Ss=np.sort(A,0); k=int(len(A)*0.15); Pt=Ss[k:len(A)-k].mean(0)
    p25=np.load(str(Z/"research"/"tabpfn"/("tabpfn_%s.npy"%f))); p35=np.load(str(Z/"research"/"tabpfn"/("tabpfn35_%s.npy"%f)))
    Tbest=0.86*Pt+0.10*p25+0.04*p35
    IRbest=np.load(str(Z/"research"/"iron5"/("xpool_%s.npy"%f)))
    s0,_,_=S(f,b[:,0],b[:,1]); s1,_,_=S(f,b[:,0],Tbest); s2,_,_=S(f,IRbest,Tbest)
    res[f]=(s0,s1,s2)
    print("%s: 基线 %.4f | 只改time %.4f (%+.4f) | 两列同改 %.4f (%+.4f)  [W_iron %.6f W_time %.6f]"%(
        f,s0,s1,s1-s0,s2,s2-s0,S(f,IRbest,Tbest)[1],S(f,IRbest,Tbest)[2]),flush=True)
print("\n平均: 基线 %.4f | 只改time %.4f (+%.4f) | 两列同改 %.4f (+%.4f)"%(
    np.mean([res[f][0] for f in res]),np.mean([res[f][1] for f in res]),np.mean([res[f][1]-res[f][0] for f in res]),
    np.mean([res[f][2] for f in res]),np.mean([res[f][2]-res[f][0] for f in res])),flush=True)
print("\n官方换算（以 T2 为锚：本地 %.4f ↔ 官方 96.5116；E235 官方 96.5136）"%np.mean([res[f][0] for f in res]),flush=True)
base_loc=np.mean([res[f][0] for f in res]); new_loc=np.mean([res[f][2] for f in res])
print("  → 若本地增益按 20%% 转移: 预计官方 ≈ %.4f"%(96.5136+0.2*(new_loc-96.3448)),flush=True)
print("  → 若本地增益按 50%% 转移: 预计官方 ≈ %.4f"%(96.5136+0.5*(new_loc-96.3448)),flush=True)
print("  → 若本地增益完全转移  : 预计官方 ≈ %.4f"%(96.5136+1.0*(new_loc-96.3448)),flush=True)
print("DONE",flush=True)