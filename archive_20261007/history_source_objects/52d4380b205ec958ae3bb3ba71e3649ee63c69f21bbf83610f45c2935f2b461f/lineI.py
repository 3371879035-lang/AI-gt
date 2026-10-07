"""Line I: 铁列堆叠（TabPFN low-skew + 141 池 OOF 时长特征）三折重测，把 2/3 折的证据钉死。"""
import sys, os, json, glob, importlib.util, time
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"ironT"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
KIT=Z/"REPRO_KIT_POOL141"
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
# 用 141 专家中"cfgpool"族的 OOF（xpool 无 fold 缓存缺 dev2 时跳过）
oof={f:[] for f in FOLDS}
for fam,tag,seed in keys:
    ok=True; v={}
    for f in FOLDS:
        p=Z/"research"/fam/"pool"/("%s__%s__%s.npz"%(tag,seed,f))
        if not p.exists(): ok=False; break
        a=np.load(str(p))["time"]
        if len(a)!=len(FOLDS[f]): ok=False; break
        v[f]=a
    if ok:
        for f in v: oof[f].append(v[f])
print("可用 OOF 专家数:",len(oof["dev0"]),flush=True)
feat=np.full(len(X),np.nan)
for f in FOLDS: feat[FOLDS[f]]=np.mean(np.stack(oof[f]),0)
cov=np.isfinite(feat)
from tabpfn import TabPFNRegressor
for f in FOLDS:
    out=OUT/("iron_%s.npy"%f)
    va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False; m&=cov
    XX=np.hstack([X,feat[:,None]])
    t0=time.time()
    mm=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    mm.fit(XX[m],Y[m,0]); p=np.asarray(mm.predict(XX[va]),float).ravel()
    np.save(str(out),p); print("ironT %s MAE %.4f [%.0fs]"%(f,float(np.abs(p-Y[va,0]).mean()),time.time()-t0),flush=True)
print("DONE_I",flush=True)