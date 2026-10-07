"""Cross-target features: use the other target's best OOF prediction as an extra input feature.
Tested cheaply with CatBoost (both directions) before spending TabPFN time."""
import sys, os, json, glob, time, importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"xtarget"; OUT.mkdir(parents=True,exist_ok=True)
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
FL=("dev0","dev1","dev2")
# OOF time column: our pool (423 arrays, mean) per fold
oof={f:[] for f in FL}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        ok=True; v={}
        for f in FL:
            q=os.path.join(os.path.dirname(p),"%s__%s__%s.npz"%(tag,seed,f))
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(FOLDS[f]): ok=False;break
            v[f]=a
        if ok: 
            for f in FL: oof[f].append(v[f])
TIME_OOF={f:np.mean(np.stack(oof[f]),0) for f in FL}
# OOF iron: TabPFN low-skew (dev1 available; dev0/dev2 if present)
IRON_OOF={}
for f in FL:
    p=Z/"research"/"iron3"/("iron_lowskew_%s.npy"%f)
    if p.exists(): IRON_OOF[f]=np.load(str(p))
CH={}
for f in FL:
    pp=(Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz") if f=="dev2" \
       else (Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))
    with np.load(pp) as z: CH[f]=(z["pred"] if f=="dev2" else z["baseline"])[:,0]
from catboost import CatBoostRegressor
def run(target, extra, folds, label):
    res=[]
    for f in folds:
        va=FOLDS[f]; mask=np.ones(len(X),bool); mask[va]=False
        Xa=X if extra is None else np.hstack([X, extra[f][:,None]])
        m=CatBoostRegressor(loss_function="MAE",iterations=1200,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=4,random_seed=7,allow_writing_files=False)
        m.fit(Xa[mask],Y[mask,target]); p=m.predict(Xa[va])
        res.append(float(np.abs(p-Y[va,target]).mean()))
    print("  %-34s %s  mean %.4f"%(label,["%.3f"%x for x in res],float(np.mean(res))),flush=True)
    return res
print("=== 铁列（dev1 有 low-skew 铁列 OOF；dev0/dev2 视情况）===",flush=True)
f1=["dev1"]
base=run(0,None,f1,"CB iron（无跨目标特征）")
withtf=run(0,{f:TIME_OOF[f] for f in f1},f1,"CB iron + 池时长的 OOF 预测")
print("  (冠军铁列 dev1 = 20.086)",flush=True)
print("=== 时长（用 low-skew 铁列 OOF 当特征）===",flush=True)
for f in ("dev1",):
    b=run(1,None,[f],"CB time（无跨目标特征）")
    e=run(1,{f:IRON_OOF[f]},[f],"CB time + low-skew 铁列 OOF 特征")
print("DONE",flush=True)