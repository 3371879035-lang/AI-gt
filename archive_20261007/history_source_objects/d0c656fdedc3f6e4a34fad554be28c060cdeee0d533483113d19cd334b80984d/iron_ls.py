"""Iron: low-skew TabPFN on dev0/dev2, then blend test vs champion (3 folds)."""
import sys, os, json, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron3"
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
from tabpfn import TabPFNRegressor
CK=str(Z/"models"/"tabpfn-v2.5-regressor-v2.5_low-skew.ckpt")
for f in ("dev0","dev2"):
    p=OUT/("iron_lowskew_%s.npy"%f)
    if p.exists(): print("reuse",f,flush=True); continue
    va=FOLDS[f]; mask=np.ones(len(X),bool); mask[va]=False
    t0=time.time()
    m=TabPFNRegressor(model_path=CK, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    m.fit(X[mask],Y[mask,0]); q=np.asarray(m.predict(X[va],output_type="median"),float).ravel()
    np.save(str(p),q); print("lowskew %s MAE %.4f [%.0fs]"%(f,float(np.abs(q-Y[va,0]).mean()),time.time()-t0),flush=True)
# blend test
CH={}; LS={}
for f in ("dev0","dev1","dev2"):
    pp=(Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz") if f=="dev2" \
       else (Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))
    with np.load(pp) as z: CH[f]=(z["pred"] if f=="dev2" else z["baseline"])[:,0]
    LS[f]=np.load(str(OUT/("iron_lowskew_%s.npy"%f)))
def mae(f,p): return float(np.abs(p-Y[FOLDS[f],0]).mean())
print("\niron: champ %.4f | lowskew %.4f"%(np.mean([mae(f,CH[f]) for f in ("dev0","dev1","dev2")]),
                                          np.mean([mae(f,LS[f]) for f in ("dev0","dev1","dev2")])),flush=True)
for w in np.arange(0,0.65,0.05):
    g=[mae(f,(1-w)*CH[f]+w*LS[f])-mae(f,CH[f]) for f in ("dev0","dev1","dev2")]
    print("  champ + %.2f*lowskew: dev0 %+.3f dev1 %+.3f dev2 %+.3f %s"%(w,g[0],g[1],g[2],"✅" if all(x<0 for x in g) else ""),flush=True)
print("DONE",flush=True)