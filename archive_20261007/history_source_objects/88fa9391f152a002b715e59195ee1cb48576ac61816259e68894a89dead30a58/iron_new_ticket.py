"""Deployment: NEW iron column = TabPFN low-skew iron with the strong time prediction as a feature.
Feature for all rows = CatBoost time model trained on all 2754 (no leakage at deployment)."""
import sys, os, json, time, importlib.util, csv, io, zipfile, hashlib
os.environ.setdefault("OMP_NUM_THREADS","6")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron6"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
from catboost import CatBoostRegressor
from tabpfn import TabPFNRegressor
t0=time.time()
cb=CatBoostRegressor(loss_function="MAE",iterations=1200,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=6,random_seed=7,allow_writing_files=False)
cb.fit(X,Y[:,1]); ftr=cb.predict(X); fte=cb.predict(XE)
print("time feature model done %.0fs"%(time.time()-t0),flush=True)
XX=np.hstack([X,ftr[:,None]]); XXE=np.hstack([XE,fte[:,None]])
nn=[]; 
for sd,name in ((0,"lowskew0"),(1,"lowskew1")):
    m=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=sd, show_progress_bar=False)
    m.fit(XX,Y[:,0]); p=np.asarray(m.predict(XXE,output_type="median"),float).ravel()
    np.save(str(OUT/("iron_new_%s.npy"%name)),p); nn.append(p)
    print("iron full-fit %s done %.0fs mean %.2f"%(name,time.time()-t0,p.mean()),flush=True)
iron_new=np.mean(np.stack(nn),0)
np.save(str(OUT/"iron_new.npy"),iron_new)
print("iron_new: mean %.2f sd %.2f min %.1f max %.1f"%(iron_new.mean(),iron_new.std(),iron_new.min(),iron_new.max()),flush=True)
# assemble ticket: new iron + best time column (from TABPFN_DUO_TRIMPOOL)
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
ids=[r[0] for r in er[1:]]; e235t=np.array([float(r[2]) for r in er[1:]])
with open(r"D:\AI+钢铁1\TABPFN_DUO_TRIMPOOL_result.csv",encoding="utf-8") as fh: du=list(csv.reader(fh))[1:]
t_new=np.array([float(r[2]) for r in du]); assert [r[0] for r in du]==ids
tag="BOTH_NEW"; q=r"D:\AI+钢铁1\%s_result.csv"%tag; z=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%tag
with open(q,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron_new,t_new): fh.write("%s,%.10f,%.10f\n"%(sid,ir,tv))
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
print("TICKET %s\n  zip %s\n  csv %s"%(tag,hashlib.sha256(open(z,'rb').read()).hexdigest(),hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()),flush=True)
print("DONE",flush=True)