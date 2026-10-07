"""TabPFN with engineered features as partner: does raising its standalone accuracy raise the blend gain?"""
import sys, os, json, glob, time, importlib.util, csv
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"tabpfn"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FE=list(core.ALL_FEATURES); X0=tr[FE].to_numpy(float)
sp=np.array([int(r["spout_no"]) for r in csv.DictReader(open(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_samples.csv",encoding="utf-8-sig"))])
idx={n:i for i,n in enumerate(FE)}
def col(M,n): return M[:,idx[n]]
def eng(X):
    A=[X]
    for a,b in (("coal_rate","all_quality"),("oxygen","air_volume"),("hot_air_temp","furnace_top_temp_avg"),("air_speed","air_volume"),("total_press_diff","furnace_top_press")):
        A.append((col(X,a)/(np.abs(col(X,b))+1e-6))[:,None])
    for a,b in (("coal_rate","hot_air_temp"),("oxygen","air_speed"),("total_press_diff","furnace_top_press"),("coke_rate","coal_rate")):
        A.append((col(X,a)*col(X,b))[:,None])
    for n in ("coal_rate","hot_air_temp","air_volume","total_press_diff","oxygen"):
        v=col(X,n); A.append(np.argsort(np.argsort(v))[:,None]/len(v))
    for n in ("coal_rate","hot_air_temp","air_volume","total_press_diff"):
        v=col(X,n); mu=np.array([v[sp==1].mean(),v[sp==2].mean()]); sd=np.array([v[sp==1].std()+1e-9,v[sp==2].std()+1e-9])
        A.append(((v-mu[sp-1])/sd[sp-1])[:,None])
    return np.hstack(A)
XE=eng(X0)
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
for f in ("dev1","dev2"):
    va=folds[f]; mask=np.ones(len(X0),bool); mask[va]=False
    t0=time.time()
    m=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_default.ckpt", device="cpu",
                      ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    m.fit(XE[mask],Y[mask,1]); tp=np.asarray(m.predict(XE[va],output_type="median"),float).ravel()
    np.save(str(OUT/("tabpfn_eng_%s.npy"%f)), tp)
    T=Y[va,1]; rho=float(np.corrcoef(tp-T,Q[f]-T)[0,1]); best=(9e9,None)
    for w in np.arange(0.02,0.31,0.02):
        v_=float(np.abs((1-w)*Q[f]+w*tp-T).mean())-float(np.abs(Q[f]-T).mean())
        if v_<best[0]: best=(v_,round(w,2))
    print("tabpfn_eng %s mae %.4f (pool %.4f) corr %.4f best w=%.2f gain %+.4f [%.0fs]"%(
        f,float(np.abs(tp-T).mean()),float(np.abs(Q[f]-T).mean()),rho,best[1],best[0],time.time()-t0),flush=True)
print("DONE",flush=True)