import sys, os, json, glob, time, importlib.util, csv, io, zipfile, hashlib
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
mine={f:[] for f in FL}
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
            if len(a)!=len(folds[f]): ok=False;break
            v[f]=a
        if ok and os.path.exists(str(Z/"research"/d/("pred_%s_%s_full.npz"%(tag,seed)))):
            for f in FL: mine[f].append(v[f])
Q={f:np.mean(np.stack(mine[f]),0) for f in FL}
# ---- (a) TabPFN with more estimators
from tabpfn import TabPFNRegressor
OUT=Z/"research"/"tabpfn"
for f in ("dev1","dev2"):
    va=folds[f]; mask=np.ones(len(X),bool); mask[va]=False
    t0=time.time()
    m=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_default.ckpt", device="cpu",
                      ignore_pretraining_limits=True, random_state=0, n_estimators=16, show_progress_bar=False)
    m.fit(X[mask],Y[mask,1]); tp=np.asarray(m.predict(X[va],output_type="median"),float).ravel()
    np.save(str(OUT/("tabpfn16_%s.npy"%f)), tp)
    T=Y[va,1]; rho=float(np.corrcoef(tp-T,Q[f]-T)[0,1]); best=(9e9,None)
    for w in np.arange(0.02,0.31,0.02):
        v_=float(np.abs((1-w)*Q[f]+w*tp-T).mean())-float(np.abs(Q[f]-T).mean())
        if v_<best[0]: best=(v_,round(w,2))
    print("tabpfn16 %s mae %.4f (pool %.4f) corr %.4f best w=%.2f gain %+.4f [%.0fs]"%(f,float(np.abs(tp-T).mean()),float(np.abs(Q[f]-T).mean()),rho,best[1],best[0],time.time()-t0),flush=True)
# ---- (b) small-deviation ticket: 0.75*E235 + 0.22*pool + 0.03*TabPFN
with open(r"D:\AI+钢铁1\RETRAINPOOL_result.csv",encoding="utf-8") as fh: rr=list(csv.reader(fh))[1:]
ids=[r[0] for r in rr]; pool=np.array([float(r[2]) for r in rr])
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
tp=np.load(str(OUT/"tabpfn_full.npy"))
dep=0.75*e235+0.22*pool+0.03*tp; dep=dep-(dep.mean()-e235.mean())
tag="W75_TABPFN"; q=r"D:\AI+钢铁1\%s_result.csv"%tag; z=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%tag
with open(q,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
print("%s zip %s csv %s  rms_vs_E235 %.4f"%(tag,hashlib.sha256(open(z,'rb').read()).hexdigest(),
      hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest(),float(np.sqrt(((dep-e235)**2).mean()))),flush=True)
print("DONE",flush=True)