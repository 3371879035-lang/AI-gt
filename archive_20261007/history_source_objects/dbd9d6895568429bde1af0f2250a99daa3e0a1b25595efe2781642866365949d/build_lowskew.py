"""Build TABPFN_LOWSKEW blend ticket (0.80 pool + 0.20 TabPFN v2.5 low-skew full-fit)."""
import sys, os, csv, io, zipfile, hashlib, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
from tabpfn import TabPFNRegressor
print("full-fit TabPFN low-skew on 2754 rows...",flush=True); t0=time.time()
m=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
m.fit(X,Y[:,1]); tp=np.asarray(m.predict(XE, output_type="median"),float).ravel()
np.save(str(Z/"research"/"tabpfn"/"tabpfn_lowskew_full.npy"), tp)
print("done %.0fs mean %.3f"%(time.time()-t0,tp.mean()),flush=True)
with open(r"D:\AI+钢铁1\RETRAINPOOL_result.csv",encoding="utf-8") as fh: rr=list(csv.reader(fh))[1:]
ids=[r[0] for r in rr]; pool=np.array([float(r[2]) for r in rr])
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
for w,tag in ((0.80,"TABPFN_LOWSKEW"),):
    dep=w*pool+(1-w)*tp; dep=dep-(dep.mean()-e235.mean())
    q=r"D:\AI+钢铁1\%s_result.csv"%tag; z=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%tag
    with open(q,"w",newline="",encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
    print("%s w=%.2f rms_vs_pool %.4f rms_vs_E235 %.4f zip %s csv %s"%(tag,w,float(np.sqrt(((dep-pool)**2).mean())),float(np.sqrt(((dep-e235)**2).mean())),
        hashlib.sha256(open(z,'rb').read()).hexdigest(),hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()),flush=True)
print("DONE",flush=True)