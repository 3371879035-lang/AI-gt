import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; OUT=Z/"research"/"div_pool_folds"; OUT.mkdir(parents=True,exist_ok=True)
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
VAR=[{"width":512},{"depth":4},{"input_noise":0.030},{"mixup_alpha":0.25},{"width":384,"depth":4},{"ema_decay":0.999},
     {"mode":"auxiliary_quantiles","aux_weight":0.3},{"learning_rate":0.0007},{"weight_decay":0.03},{"batch_size":64},
     {"quantiles":[0.2,0.5,0.8]},{"width":256,"depth":2}]
seeds=[600001+i for i in range(24)]
sh,ns=int(sys.argv[1]),int(sys.argv[2])
for s in seeds[sh::ns]:
    for f in ("dev0","dev1","dev2"):
        out=OUT/("d_%d__%s.npz"%(s,f))
        if out.exists(): continue
        cfg=dict(BASE); cfg["inner_fraction"]=0.3; cfg.update(VAR[s%len(VAR)])
        va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
        p,_=D.fit_predict(cfg,X[m],Y[m],X[va],seed=s,feature_names=core.ALL_FEATURES)
        np.savez_compressed(str(out), time=np.asarray(p[:,1],float))
        print("d_%d %s done"%(s,f),flush=True)
print("A shard %d done"%sh,flush=True)