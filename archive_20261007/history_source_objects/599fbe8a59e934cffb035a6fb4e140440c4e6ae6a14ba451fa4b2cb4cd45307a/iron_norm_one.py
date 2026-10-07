import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="4"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts")
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
OUT=Z/"research"/"iron_norm"; OUT.mkdir(parents=True,exist_ok=True)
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
SC,OFF=500.0,200.0
def enc(v): return (v-OFF)/SC
def dec(v): return v*SC+OFF
name=sys.argv[1]; vj=json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig")); seed=int(sys.argv[3])
cfg=dict(BASE); cfg.update(vj); cfg["target_scope"]="iron"; cfg["epochs"]=400; cfg.setdefault("patience",60)
if cfg.get("backbone")=="mlp":
    cfg["input_features"]=list(core.ALL_FEATURES); cfg["pair_names"]=None; cfg["interaction_kind"]="product"
res={}
for f in ("dev0","dev1","dev2"):
    out=OUT/("%s__%s__%s.npy"%(name,vj.__str__().replace(" ","")[:40],f))
    va=F[f]; m=np.ones(len(X),bool); m[va]=False
    Yn=Y.copy(); Yn[:,0]=enc(Y[:,0])
    t0=time.time(); p,_=D.fit_predict(cfg,X[m],Yn[m],X[va],seed=seed,feature_names=core.ALL_FEATURES)
    pr=dec(np.asarray(p[:,0],float))
    np.save(str(OUT/("%s__%s.npy"%(name,f))),pr)
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        inc=z["pred"][:,0].copy(); yt=z["truth"][:,0].copy()
    mae=float(np.abs(pr-yt).mean()); incm=float(np.abs(inc-yt).mean())
    r=float(np.corrcoef(pr-inc,yt-inc)[0,1]); b=float(np.abs(0.8*inc+0.2*pr-yt).mean())
    print("%-10s %-28s %s MAE %.3f (inc %.3f) corr %+.3f | 0.8/0.2 blend MAE %.3f | [%.0fs]"%(name,str(vj)[:28],f,mae,incm,r,b,time.time()-t0),flush=True)
print("DONE",name,flush=True)