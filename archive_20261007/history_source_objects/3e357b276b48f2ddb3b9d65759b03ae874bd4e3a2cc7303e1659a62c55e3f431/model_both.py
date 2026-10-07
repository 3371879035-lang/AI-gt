"""BOTH_NEW_v2: iron = TabPFN low-skew trained WITH the time-feature (stacking), time = DUO column.
Both columns are MODEL OUTPUTS; the pipeline is deterministic and re-runnable."""
import sys, os, glob, json, csv, io, zipfile, hashlib, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"final_build"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
# ---- time feature: pool OOF for the 2065 covered rows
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
feat=np.full(len(X),np.nan)
for f in FOLDS: feat[FOLDS[f]]=np.mean(np.stack(oof[f]),0)
cov=np.isfinite(feat)
print("rows with time feature: %d"%cov.sum(),flush=True)
# ---- test-side feature: the DUO time column (our best deployed time model)
with open(r"D:\AI+钢铁1\TABPFN_DUO_TRIMPOOL_result.csv",encoding="utf-8") as fh: du=list(csv.reader(fh))[1:]
t_new=np.array([float(r[2]) for r in du]); ids=[r[0] for r in du]
XX=np.hstack([X,feat[:,None]]); XXE=np.hstack([XE,t_new[:,None]])
from tabpfn import TabPFNRegressor
CK=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt"
t0=time.time()
mm=TabPFNRegressor(model_path=CK, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
mm.fit(XX[cov],Y[cov,0]); iron_new=np.asarray(mm.predict(XXE),float).ravel()
np.save(str(OUT/"iron_v2.npy"),iron_new); np.save(str(OUT/"time_v2.npy"),t_new)
print("iron+time model outputs done %.0fs | iron mean %.2f sd %.2f"%(time.time()-t0,iron_new.mean(),iron_new.std()),flush=True)
tag="MODEL_BOTH"; q=r"D:\AI+钢铁1\%s_result.csv"%tag; z=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%tag
with open(q,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron_new,t_new): fh.write("%s,%.10f,%.10f\n"%(sid,ir,tv))
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
h1=hashlib.sha256(open(z,'rb').read()).hexdigest(); h2=hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()
print("TICKET %s\n  zip %s\n  csv %s"%(tag,h1,h2),flush=True)
json.dump({"zip_sha256":h1,"csv_sha256":h2,"iron_model":"tabpfn-v2.5-regressor-v2.5_low-skew.ckpt (seed0, median)",
           "iron_features":"22 raw + pool-OOF time (train) / DUO time column (test)",
           "time_column":"TABPFN_DUO_TRIMPOOL (0.86*trim15 pool + 0.10*TabPFN2.5 + 0.04*TabPFN3.5)"},
          open(OUT/"MODEL_BOTH_manifest.json","w"),indent=1)
print("DONE",flush=True)