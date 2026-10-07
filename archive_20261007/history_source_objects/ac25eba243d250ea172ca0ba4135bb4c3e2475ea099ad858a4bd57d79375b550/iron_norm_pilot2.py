import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
BASE=json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))
SC=500.0; OFF=200.0
def enc(v): return (v-OFF)/SC
def dec(v): return v*SC+OFF
# incumbent yardstick
E={}
for f in ("dev0",):
    with np.load(str(Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts")/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]=z["pred"][:,0].copy(); ytrue=z["truth"][:,0].copy()
inc_mae=float(np.abs(E["dev0"]-ytrue).mean()); inc_std=float(E["dev0"].std())
print("incumbent dev0 iron MAE %.3f (pred std %.2f, truth std %.2f)"%(inc_mae,inc_std,ytrue.std()),flush=True)
VAR=[{"width":16,"depth":2},{"width":256,"depth":3},{"width":512,"depth":4},{"width":1024,"depth":4},
     {"width":256,"depth":3,"backbone":"mlp"},{"width":512,"depth":4,"backbone":"mlp"}]
for i,var in enumerate(VAR):
    cfg=dict(BASE); cfg.update(var); cfg["target_scope"]="iron"; cfg["epochs"]=400; cfg["patience"]=60
    if cfg.get("backbone")=="mlp":
        cfg["input_features"]=list(core.ALL_FEATURES); cfg["pair_names"]=None; cfg["interaction_kind"]="product"
    va=F["dev0"]; m=np.ones(len(X),bool); m[va]=False
    Yn=Y.copy(); Yn[:,0]=enc(Y[:,0])
    t0=time.time()
    try:
        p,_=D.fit_predict(cfg,X[m],Yn[m],X[va],seed=900001+i,feature_names=core.ALL_FEATURES)
    except Exception as e:
        print("cfg %-40s FAIL %s %s"%(str(var),type(e).__name__,str(e)[:100]),flush=True); continue
    pr=dec(np.asarray(p[:,0],float)); y=Y[va,0]
    mae=float(np.abs(pr-y).mean()); wm=float(np.abs(pr-y).sum()/np.abs(y).sum())
    r=float(np.corrcoef(pr-E["dev0"], y-ytrue)[0,1])
    blend=float(np.abs(0.8*E["dev0"]+0.2*pr-y).mean())
    print("cfg %-40s MAE %8.3f WMAPE %.5f | err_corr %+.3f | 0.8inc+0.2this MAE %.3f (inc %.3f) [%.0fs]"%(
        str(var),mae,wm,r,blend,inc_mae,time.time()-t0),flush=True)
print("done")