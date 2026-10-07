"""端到端重训：按 expert_keys.json 用复现包里的代码重训每个专家，输出到 REPRO_RUN141。
用法: python retrain.py <shard> <nshards>   （多进程分片并行）"""
import sys, os, json, importlib.util, time
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
KIT=Path(r"Z:\REPRO_KIT_POOL141"); CODE=KIT/"code"; OUT=Path(os.environ.get("FRESH_OUT", r"Z:\REPRO_RUN141_FRESH"))
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx", CODE/"distribution_x.py"); core=load("dioc", Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")/"data_io.py")
tr=core.read_train(Path(r"Z:\repro_repo\work\v20y_final_20260926\data")); te=core.read_test(Path(r"Z:\repro_repo\work\v20y_final_20260926\data"))
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
BASE=json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
CFGm={}; exec(compile((CODE/"train_cfg.py").read_text(encoding="utf-8"),"tcfg","exec"), CFGm)
Xm={}; exec(compile((CODE/"train_x.py").read_text(encoding="utf-8"),"tx","exec"), Xm)
CFG_C=CFGm["CFG"]; CFG_X=Xm["VAR"]
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
sh=int(sys.argv[1]); ns=int(sys.argv[2]); mine=keys[sh::ns]
print("shard %d/%d: %d experts"%(sh,ns,len(mine)),flush=True)
for fam,tag,seed in mine:
    out=OUT/("%s_%s_%s.npy"%(fam,tag,seed))
    if out.exists(): continue
    base=dict(CFGm["BASE"]) if fam=="cfgpool" else dict(Xm["BASE"])   # 各族正确的 BASE（train_x 会覆盖 inner_fraction=0.3）
    cfg=base; cfg.update((CFG_C if fam=="cfgpool" else CFG_X)[tag])
    t0=time.time()
    p,_=D.fit_predict(cfg,X,Y,XE,seed=int(seed),feature_names=core.ALL_FEATURES)
    np.save(str(out), np.asarray(p[:,1],float))
    print("  %s %s %s done %.0fs"%(fam,tag,seed,time.time()-t0),flush=True)
print("shard %d done"%sh,flush=True)