"""Standalone result files from each downloaded foundation model (own time column, champion iron)."""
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
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
ids=[r[0] for r in er[1:]]; iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
OUT=Z/"research"/"standalone"; OUT.mkdir(parents=True,exist_ok=True)
def save(pred_vec, tag):
    dep=np.asarray(pred_vec,float).ravel()
    dep=dep-(dep.mean()-e235.mean())            # level-align to E235 (same convention as all our tickets)
    q=r"D:\AI+钢铁1\%s_result.csv"%tag; z=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%tag
    with open(q,"w",newline="",encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
    np.save(str(OUT/(tag+"_full.npy")), dep)
    print("%-22s zip %s  csv %s  mean %.3f sd %.3f"%(tag,hashlib.sha256(open(z,'rb').read()).hexdigest()[:20],
          hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()[:20],dep.mean(),dep.std()),flush=True)
# 1) TabPFN default + low-skew: reuse saved full-fit predictions
for nm,f in (("TABPFN_ONLY","tabpfn_full.npy"),("TABPFN_LOWSKEW_ONLY","tabpfn_lowskew_full.npy")):
    p=Z/"research"/"tabpfn"/f
    if p.exists(): save(np.load(str(p)),nm)
    else: print("missing",f,flush=True)
# 2) TabICL v2
try:
    from tabicl import TabICLRegressor
    t0=time.time(); m=TabICLRegressor(model_path=r"Z:\models\tabicl-regressor-v2-20260212.ckpt", device="cpu", allow_auto_download=False, random_state=0, verbose=False)
    m.fit(X,Y[:,1]); p=np.asarray(m.predict(XE),float).ravel(); print("tabicl full %.0fs"%(time.time()-t0),flush=True); save(p,"TABICL_ONLY")
except Exception as e: print("tabicl FAIL",type(e).__name__,str(e)[:200],flush=True)
# 3) TabDPT
try:
    from tabdpt import TabDPTRegressor
    t0=time.time(); m=TabDPTRegressor(device="cpu"); m.fit(X,Y[:,1]); p=np.asarray(m.predict(XE),float).ravel()
    print("tabdpt full %.0fs"%(time.time()-t0),flush=True); save(p,"TABDPT_ONLY")
except Exception as e: print("tabdpt FAIL",type(e).__name__,str(e)[:200],flush=True)
print("DONE",flush=True)