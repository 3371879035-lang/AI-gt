"""Build TABPFN_BLEND ticket: 0.90*RETRAINPOOL column + 0.10*TabPFN v2.5 (full-fit on 2754 rows),
level-neutralised to E235; iron byte-identical to E235."""
import sys, os, json, csv, io, zipfile, hashlib, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
print("fitting TabPFN v2.5 on full 2754 rows (CPU)...",flush=True)
t0=time.time()
from tabpfn import TabPFNRegressor
m=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_default.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
m.fit(X,Y[:,1]); tp=np.asarray(m.predict(XE, output_type="median"),float).ravel()
np.save(str(Z/"research"/"tabpfn"/"tabpfn_full.npy"), tp)
print("tabpfn full-fit done %.0fs  mean %.3f"%(time.time()-t0, tp.mean()),flush=True)
with open(r"D:\AI+钢铁1\RETRAINPOOL_result.csv",encoding="utf-8") as fh: rr=list(csv.reader(fh))[1:]
ids=[r[0] for r in rr]; pool=np.array([float(r[2]) for r in rr])
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
eids=[r[0] for r in er[1:]]; iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
assert ids==eids
dep=0.90*pool+0.10*tp; dep=dep-(dep.mean()-e235.mean())
print("deploy: mean|d| vs pool %.4f | rms vs pool %.4f | vs E235 mean|d| %.4f rms %.4f"%(
  np.abs(dep-pool).mean(),float(np.sqrt(((dep-pool)**2).mean())),np.abs(dep-e235).mean(),float(np.sqrt(((dep-e235)**2).mean()))),flush=True)
q=r"D:\AI+钢铁1\TABPFN_BLEND_result.csv"; z=r"D:\AI+钢铁1\求放过_TABPFN_BLEND_bf_tap_predict_round2.zip"
with open(q,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
r2=list(csv.reader(io.StringIO(zipfile.ZipFile(z).read("result.csv").decode("utf-8-sig"))))
ok=len(r2)==323 and [x[0] for x in r2[1:]]==ids and [x[1] for x in r2[1:]]==iron
print("\nZIP %s\n  zip %s\n  csv %s\n  QA(322行/ID/铁列) %s"%(z,hashlib.sha256(open(z,'rb').read()).hexdigest(),
      hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest(),ok),flush=True)
print("DONE",flush=True)