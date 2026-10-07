"""IRON11: honest iron model = TabPFN on ALL_FEATURES + w07 OOF time feature (each row out-of-sample).
Feature alignment: each OOF block mean aligned to the deployed column level (label-free)."""
import sys, os, json, time, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
MODE=sys.argv[1]; NAME=sys.argv[2]; CKN=sys.argv[3]; NT=int(sys.argv[4]) if len(sys.argv)>4 else 4
import torch; torch.set_num_threads(NT)
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron11"; OUT.mkdir(parents=True,exist_ok=True)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
P=np.load(str(Z/"research"/"iron_w07_oof.npy")); feat=P[:,1].copy()
LVL=126.24783052173914
if MODE=="aligned":
    allv=np.unique(np.concatenate([FOLDS[f] for f in FOLDS]))
    rest=np.setdiff1d(np.arange(len(feat)),allv)
    for b in [FOLDS["dev0"],FOLDS["dev1"],FOLDS["dev2"],rest]:
        feat[b]=feat[b]-(feat[b].mean()-LVL)
print("%s/%s feature mean %.4f std %.4f (mode %s)"%(NAME,MODE,feat.mean(),feat.std(),MODE),flush=True)
XX=np.hstack([X,feat[:,None]])
from tabpfn import TabPFNRegressor
CK=r"Z:\models" if not CKN.endswith(".pt") else CKN
path=str(Z/"models"/CKN) if not os.path.isabs(CKN) else CKN
for f in FOLDS:
    out=OUT/("i11_%s_%s_%s.npy"%(NAME,MODE,f))
    if out.exists():
        print("skip existing",out.name,flush=True); continue
    t0=time.time(); va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
    mm=TabPFNRegressor(model_path=path,device="cpu",ignore_pretraining_limits=True,random_state=0,show_progress_bar=False)
    mm.fit(XX[m],Y[m,0]); p=np.asarray(mm.predict(XX[va]),float).ravel()
    np.save(str(out),p)
    print("I11 %s %s %s MAE %.4f (incumbent %.4f) [%.0fs]"%(NAME,MODE,f,float(np.abs(p-Y[va,0]).mean()),
        float(np.abs(P[va,0]-Y[va,0]).mean()),time.time()-t0),flush=True)
print("DONE",NAME,MODE,flush=True)