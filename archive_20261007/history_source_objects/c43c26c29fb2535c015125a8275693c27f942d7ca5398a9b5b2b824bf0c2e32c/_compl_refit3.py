import os,sys,json,importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
g=json.loads((Z/"research"/"dream_rsi_v4"/"best_genome.json").read_text())
for k in ("width","depth","epochs","min_epochs","patience","batch_size","eval_every"):
    g[k]=int(float(g[k]))
for k in ("learning_rate","weight_decay","aux_weight","inner_fraction","mixup_alpha","input_noise","ema_decay"):
    g[k]=float(g[k])
g["input_features"]=[str(s) for s in g["input_features"]]
g["pair_names"]=[[str(a),str(b)] for a,b in g["pair_names"]]
g["quantiles"]=[float(q) for q in g["quantiles"]]
g["target_scope"]="time"
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
p,m=D.fit_predict(g,X,Y,XE,seed=340001,feature_names=list(core.ALL_FEATURES))
np.save(sys.argv[1], np.asarray(p[:,1],float))
print("saved",sys.argv[1],"sum=%.6f"%float(np.sum(p[:,1])),flush=True)