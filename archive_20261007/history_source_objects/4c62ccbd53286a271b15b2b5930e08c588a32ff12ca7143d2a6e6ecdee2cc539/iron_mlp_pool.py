"""A: iron MLP ensemble members (backbone=mlp) - 3 folds each."""
import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
OUT=Z/"research"/"iron_mlp"; OUT.mkdir(parents=True,exist_ok=True)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
SC,OFF=500.0,200.0
sh,ns=int(sys.argv[1]),int(sys.argv[2])
VAR=[{"width":256,"depth":3},{"width":512,"depth":3},{"width":256,"depth":4},{"width":512,"depth":2},
     {"width":384,"depth":3,"learning_rate":0.0007},{"width":512,"depth":4,"weight_decay":0.03},
     {"width":256,"depth":3,"input_noise":0.03},{"width":512,"depth":3,"mixup_alpha":0.25},
     {"width":256,"depth":5},{"width":768,"depth":3},{"width":256,"depth":3,"epochs":800,"patience":80},
     {"width":512,"depth":3,"batch_size":64}]
seeds=[910000+i for i in range(len(VAR))]
for i in range(len(VAR))[sh::ns]:
    s=seeds[i]; vj=VAR[i]
    cfg=dict(json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8")))
    cfg.update(vj); cfg["target_scope"]="iron"; cfg["backbone"]="mlp"
    cfg["input_features"]=list(core.ALL_FEATURES); cfg["pair_names"]=None; cfg["interaction_kind"]="product"
    cfg.setdefault("epochs",400); cfg.setdefault("patience",60)
    for f in ("dev0","dev1","dev2"):
        out=OUT/("m%d__%s.npz"%(i,f))
        if out.exists(): continue
        va=F[f]; m=np.ones(len(X),bool); m[va]=False
        Yn=Y.copy(); Yn[:,0]=(Y[:,0]-OFF)/SC
        t0=time.time()
        p,_=D.fit_predict(cfg,X[m],Yn[m],X[va],seed=s,feature_names=core.ALL_FEATURES)
        np.savez_compressed(str(out), iron=np.asarray(p[:,0],float)*SC+OFF)
        print("m%d %s cfg %s [%.0fs]"%(i,f,str(vj)[:40],time.time()-t0),flush=True)
print("A shard %d done"%sh,flush=True)