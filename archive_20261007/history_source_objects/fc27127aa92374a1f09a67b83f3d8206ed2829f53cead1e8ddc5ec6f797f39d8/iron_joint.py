import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts")
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FL=("dev0","dev1","dev2")
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
SC,OFF=500.0,200.0
CFGS=[("both_w256",{"width":256,"depth":3,"target_scope":"both"}),
      ("both_w512",{"width":512,"depth":3,"target_scope":"both"}),
      ("both_aux",{"width":512,"depth":3,"target_scope":"both","mode":"auxiliary_quantiles","aux_weight":0.5}),
      ("iron_w512_long",{"width":512,"depth":3,"target_scope":"iron","epochs":900,"patience":120})]
sh,ns=int(sys.argv[1]),int(sys.argv[2])
for nm,ov in CFGS[sh::ns]:
    cfg=dict(json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))); cfg.update(ov)
    cfg["backbone"]="mlp"; cfg["input_features"]=list(core.ALL_FEATURES); cfg["pair_names"]=None; cfg["interaction_kind"]="product"
    cfg.setdefault("epochs",400); cfg.setdefault("patience",60)
    for f in FL:
        va=F[f]; m=np.ones(len(X),bool); m[va]=False
        Yn=Y.copy(); Yn[:,0]=(Y[:,0]-OFF)/SC
        t0=time.time()
        p,_=D.fit_predict(cfg,X[m],Yn[m],X[va],seed=940001,feature_names=core.ALL_FEATURES)
        pr=np.asarray(p[:,0],float)*SC+OFF
        with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
            inc=z["pred"][:,0]; yt=z["truth"][:,0]
        inc_mae=float(np.abs(inc-yt).mean()); mae=float(np.abs(pr-yt).mean())
        c=pr-(pr.mean()-inc.mean()); b=float(np.abs(0.5*inc+0.5*c-yt).mean())
        print("%-16s %s iron MAE %.3f (inc %.3f) | 50/50 MAE %.3f [%.0fs]"%(nm,f,mae,inc_mae,b,time.time()-t0),flush=True)
print("shard %d done"%sh,flush=True)