import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; OUT=Z/"research"/"div_pool"; OUT.mkdir(parents=True,exist_ok=True)
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
BASE=json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))
VAR=[{"width":512},{"depth":4},{"input_noise":0.030},{"mixup_alpha":0.25},
     {"width":384,"depth":4},{"ema_decay":0.999},{"mode":"auxiliary_quantiles","aux_weight":0.3},
     {"learning_rate":0.0007},{"weight_decay":0.03},{"batch_size":64},{"quantiles":[0.2,0.5,0.8]},{"width":256,"depth":2}]
sh,ns=int(sys.argv[1]),int(sys.argv[2]); seeds=[600001+i for i in range(24)][sh::ns]
for s in seeds:
    out=OUT/("d_%d.npy"%s)
    if out.exists(): print("skip",s,flush=True); continue
    cfg=dict(BASE); cfg["inner_fraction"]=0.3; cfg.update(VAR[s%len(VAR)])
    t0=time.time()
    try:
        p,_=D.fit_predict(cfg,X,Y,XE,seed=s,feature_names=core.ALL_FEATURES)
    except Exception as e:
        print("seed %d FAIL %s %s"%(s,type(e).__name__,str(e)[:120]),flush=True); continue
    np.save(str(out), np.asarray(p[:,1],float)); print("seed %d cfg %s [%.0fs]"%(s,VAR[s%len(VAR)],time.time()-t0),flush=True)
print("shard %d done"%sh,flush=True)