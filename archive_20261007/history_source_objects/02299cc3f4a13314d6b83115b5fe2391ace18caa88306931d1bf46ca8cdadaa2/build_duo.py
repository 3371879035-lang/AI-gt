"""Build the 3-way ticket: trim-pool + 10% TabPFN2.5 + 4% TabPFN3.5 (needs a full-fit of 3.5)."""
import sys, os, glob, csv, io, zipfile, hashlib, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"tabpfn"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
p35=OUT/"tabpfn35_full.npy"
if not p35.exists():
    from tabpfn import TabPFNRegressor
    print("full-fit TabPFN 3.5 on 2754 rows ...",flush=True); t0=time.time()
    m=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v3.5-20260909.safetensors", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    m.fit(X,Y[:,1]); p=np.asarray(m.predict(XE,output_type="median"),float).ravel()
    np.save(str(p35), p); print("done %.0fs"%(time.time()-t0),flush=True)
else: print("reuse",p35,flush=True)
# recompute trim pool (423 full preds)
fulls=[]
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        fp=Z/"research"/d/("pred_%s_%s_full.npz"%(tag,seed))
        if fp.exists():
            with np.load(str(fp)) as z: fulls.append(z["pred"][:,1])
A=np.stack(fulls); S=np.sort(A,0); k=int(len(A)*0.15); pool_trim=S[k:len(A)-k].mean(0)
p25=np.load(str(OUT/"tabpfn_full.npy")); p3=np.load(str(p35))
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
ids=[r[0] for r in er[1:]]; iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
w25,w35=0.10,0.04
dep=(1-w25-w35)*pool_trim+w25*p25+w35*p3; dep=dep-(dep.mean()-e235.mean())
tag="TABPFN_DUO_TRIMPOOL"; q=r"D:\AI+钢铁1\%s_result.csv"%tag; z=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%tag
with open(q,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
print("%s (trim0.15 pool + %.0f%% pfn2.5 + %.0f%% pfn3.5)"%(tag,w25*100,w35*100),flush=True)
print("  zip %s"%hashlib.sha256(open(z,'rb').read()).hexdigest(),flush=True)
print("  csv %s"%hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest(),flush=True)
print("  rms_vs_E235 %.4f"%float(np.sqrt(((dep-e235)**2).mean())),flush=True)
print("DONE",flush=True)