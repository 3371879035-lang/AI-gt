import os,sys,json,importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py")
g=json.loads((Z/"research"/"dream_rsi_v4"/"best_genome.json").read_text())
# coerce the JSON round-trip (default=str) back to proper types
for k in ("width","depth","epochs","min_epochs","patience","batch_size"):
    g[k]=int(float(g[k]))
for k in ("learning_rate","weight_decay","aux_weight","inner_fraction","mixup_alpha","input_noise","ema_decay"):
    g[k]=float(g[k])
for k in ("input_features","pair_names","quantiles"):
    if k in g and g[k] is not None: g[k]=[list(x) if isinstance(x,list) else x for x in g[k]]
g["target_scope"]="time"
hdr=open(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_features.csv",encoding="utf-8").readline().strip().split(",")[1:]
X=np.genfromtxt(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_features.csv",delimiter=",",skip_header=1)[:,1:]
Y=np.genfromtxt(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_samples.csv",delimiter=",",skip_header=1,usecols=(2,3))
XE=np.genfromtxt(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"test_features.csv",delimiter=",",skip_header=1)[:,1:]
p,m=D.fit_predict(g,X,Y,XE,seed=340001,feature_names=list(hdr))
np.save(sys.argv[1], np.asarray(p[:,1],float))
print("saved",sys.argv[1],float(np.sum(p[:,1])),flush=True)