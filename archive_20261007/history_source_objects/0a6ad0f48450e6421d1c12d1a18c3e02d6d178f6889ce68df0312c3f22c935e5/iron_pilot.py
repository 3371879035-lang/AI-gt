import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; OUT=Z/"research"/"iron_pool_pilot"; OUT.mkdir(parents=True,exist_ok=True)
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                   ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                   ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
BASE=json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))
CFGm={}; exec(compile((KIT/"code"/"train_cfg.py").read_text(encoding="utf-8"),"tcfg","exec"), CFGm)
Xm={}; exec(compile((KIT/"code"/"train_x.py").read_text(encoding="utf-8"),"tx","exec"), Xm)
VAR=[{"width":512},{"depth":4},{"input_noise":0.03},{"mixup_alpha":0.25},{"width":384,"depth":4},{"ema_decay":0.999},
     {"learning_rate":0.0007},{"weight_decay":0.03},{"batch_size":64},{"width":256,"depth":2},
     {"width":64,"depth":3},{"width":1024},{"depth":5},{"input_noise":0.06},{"mixup_alpha":0.4},{"inner_fraction":0.4}]
sh,ns=int(sys.argv[1]),int(sys.argv[2]); seeds=[800001+i for i in range(16)]
for s in seeds[sh::ns]:
    for f in ("dev0","dev1","dev2"):
        out=OUT/("i_%d__%s.npz"%(s,f))
        if out.exists(): continue
        cfg=dict(BASE); cfg["target_scope"]="iron"; cfg.update(VAR[s%len(VAR)])
        va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
        p,_=D.fit_predict(cfg,X[m],Y[m],X[va],seed=s,feature_names=core.ALL_FEATURES)
        np.savez_compressed(str(out), iron=np.asarray(p[:,0],float))
        y=Y[va,0]; mae=float(np.abs(p[:,0]-y).mean()); wm=float(np.abs(p[:,0]-y).sum()/np.abs(y).sum())
        print("i_%d %s MAE %.3f WMAPE %.5f"%(s,f,mae,wm),flush=True)
print("B shard %d done"%sh,flush=True)