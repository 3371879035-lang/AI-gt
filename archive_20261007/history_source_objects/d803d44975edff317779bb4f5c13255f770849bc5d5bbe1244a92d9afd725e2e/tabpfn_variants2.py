import sys, os, json, glob, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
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
from tabpfn import TabPFNRegressor
OUT=Z/"research"/"tabpfn"
variants=[("small","tabpfn-v2.5-regressor-v2.5_small-samples.ckpt"),("variant","tabpfn-v2.5-regressor-v2.5_variant.ckpt"),("realvar","tabpfn-v2.5-regressor-v2.5_real-variant.ckpt")]
for nm,ckn in variants:
    ck=str(Z/"models"/ckn)
    for f in ("dev1","dev2"):
        va=folds[f]; mask=np.ones(len(X),bool); mask[va]=False
        t0=time.time()
        try:
            m=TabPFNRegressor(model_path=ck, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
            m.fit(X[mask],Y[mask,1]); tp=np.asarray(m.predict(X[va],output_type="median"),float).ravel()
        except Exception as e:
            print("%s %s FAIL %s %s"%(nm,f,type(e).__name__,str(e)[:120]),flush=True); continue
        np.save(str(OUT/("tabpfn_%s_%s.npy"%(nm,f))), tp)
        T=Y[va,1]; rho=float(np.corrcoef(tp-T,Q[f]-T)[0,1])
        best=(9e9,None)
        for w in np.arange(0.02,0.31,0.02):
            v_=float(np.abs((1-w)*Q[f]+w*tp-T).mean())
            if v_<best[0]: best=(v_-(np.abs(Q[f]-T).mean()),round(w,2))
        print("%-8s %s mae %.4f corr %.4f best w=%.2f gain %+.4f [%.0fs]"%(nm,f,float(np.abs(tp-T).mean()),rho,best[1],best[0],time.time()-t0),flush=True)
print("DONE",flush=True)