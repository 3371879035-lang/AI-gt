"""Clean iron recipe: feature = our BEST time column only (pool OOF for the 2065 dev rows,
DUO column for the 322 test rows). No CatBoost anywhere."""
import sys, os, glob, json, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron9"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
# pool OOF time for the 2065 covered rows
oof={f:[] for f in FOLDS}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for q in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(q)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        v={}; ok=True
        for f in FOLDS:
            w=os.path.join(os.path.dirname(q),"%s__%s__%s.npz"%(tag,seed,f))
            if not os.path.exists(w): ok=False; break
            a=np.load(w)["time"]
            if len(a)!=len(FOLDS[f]): ok=False; break
            v[f]=a
        if ok:
            for f in v: oof[f].append(v[f])
POOL_T={f:np.mean(np.stack(oof[f]),0) for f in FOLDS}
from tabpfn import TabPFNRegressor
CK=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt"
for f in FOLDS:
    out=OUT/("iron_clean_%s.npy"%f); va=FOLDS[f]
    TR=set()
    for g in FOLDS: TR.update(FOLDS[g].tolist())
    m=np.zeros(len(X),bool)
    for i in TR: m[i]=True
    m[va]=False
    feat=np.full(len(X),np.nan); feat[va]=POOL_T[f]
    # training rows: use their own pool OOF (available via other folds' valid sets)
    pos={}
    for g in FOLDS: pos[g]=FOLDS[g]
    for g in FOLDS:
        for i,ri in enumerate(FOLDS[g]): feat[ri]=POOL_T[g][i]
    assert np.isfinite(feat[m]).all()
    XX=np.hstack([X,feat[:,None]])
    t0=time.time()
    mm=TabPFNRegressor(model_path=CK, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    mm.fit(XX[m],Y[m,0]); p=np.asarray(mm.predict(XX[va]),float).ravel()
    np.save(str(out),p)
    print("CLEAN iron %s MAE %.4f  (旧: 无特征 %.4f | 强池特征 %.4f) [%.0fs]"%(
        f,float(np.abs(p-Y[va,0]).mean()),
        float(np.abs(np.load(str(Z/"research"/"iron3"/("iron_lowskew_%s.npy"%f)))-Y[va,0]).mean()),
        float(np.abs(np.load(str(Z/"research"/"iron5"/("xpool_%s.npy"%f)))-Y[va,0]).mean()), time.time()-t0),flush=True)
print("DONE",flush=True)