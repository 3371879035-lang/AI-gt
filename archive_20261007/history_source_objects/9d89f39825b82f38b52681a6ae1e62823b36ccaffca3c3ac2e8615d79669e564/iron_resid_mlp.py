"""B: iron RESIDUAL models (target = truth_iron - incumbent_iron, OOF base) - 3 folds each."""
import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts")
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
OUT=Z/"research"/"iron_resid"; OUT.mkdir(parents=True,exist_ok=True)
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
INC={}; YT={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        INC[f]=z["pred"][:,0].copy(); YT[f]=z["truth"][:,0].copy()
SC,OFF=50.0,200.0
sh,ns=int(sys.argv[1]),int(sys.argv[2])
VAR=[{"width":256,"depth":3},{"width":512,"depth":3},{"width":512,"depth":4},{"width":256,"depth":5},
     {"width":768,"depth":3},{"width":256,"depth":3,"input_noise":0.03},{"width":512,"depth":3,"mixup_alpha":0.25},
     {"width":512,"depth":3,"weight_decay":0.03}]
seeds=[920000+i for i in range(len(VAR))]
for i in range(len(VAR))[sh::ns]:
    s=seeds[i]; vj=VAR[i]
    cfg=dict(json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8")))
    cfg.update(vj); cfg["target_scope"]="iron"; cfg["backbone"]="mlp"
    cfg["input_features"]=list(core.ALL_FEATURES); cfg["pair_names"]=None; cfg["interaction_kind"]="product"
    cfg.setdefault("epochs",400); cfg.setdefault("patience",60)
    for f in FL:
        out=OUT/("r%d__%s.npz"%(i,f))
        if out.exists(): continue
        others=[g for g in FL if g!=f]
        idx=np.concatenate([F[g] for g in others])
        base=np.concatenate([INC[g] for g in others]); res=np.concatenate([YT[g]-INC[g] for g in others])
        Yn=np.c_[(res+OFF)/SC, Y[idx,1]]
        va=F[f]; t0=time.time()
        p,_=D.fit_predict(cfg,X[idx],Yn,X[va],seed=s,feature_names=core.ALL_FEATURES)
        pr=np.asarray(p[:,0],float)*SC-OFF
        np.savez_compressed(str(out), resid=pr, base=INC[f], truth=YT[f])
        oh=float(np.abs(INC[f]-YT[f]).mean()); nh=float(np.abs(INC[f]+pr-YT[f]).mean())
        print("r%d %s cfg %s resid_MAE_alone %.2f | base MAE %.3f -> base+resid %.3f [%.0fs]"%(i,f,str(vj)[:32],float(np.abs(pr-(YT[f]-INC[f])).mean()),oh,nh,time.time()-t0),flush=True)
print("B shard %d done"%sh,flush=True)