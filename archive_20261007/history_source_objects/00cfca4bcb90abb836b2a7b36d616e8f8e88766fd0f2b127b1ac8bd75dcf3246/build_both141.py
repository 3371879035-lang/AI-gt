"""MODEL_BOTH_141: iron = TabPFN low-skew with pinned-141-pool OOF time feature (train) /
DUO141 time column (test); time = DUO141 column. All inputs pinned & reproducible."""
import sys, os, json, glob, csv, io, zipfile, hashlib, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"both141"; KIT=Z/"REPRO_KIT_POOL141"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
oof={f:[] for f in FOLDS}
for fam,tag,seed in keys:
    ok=True; v={}
    for f in FOLDS:
        p=Z/"research"/fam/"pool"/("%s__%s__%s.npz"%(tag,seed,f))
        if not p.exists(): ok=False; break
        a=np.load(str(p))["time"]
        if len(a)!=len(FOLDS[f]): ok=False; break
        v[f]=a
    if ok:
        for f in v: oof[f].append(v[f])
feat=np.full(len(X),np.nan)
for f in FOLDS: feat[FOLDS[f]]=np.mean(np.stack(oof[f]),0)
cov=np.isfinite(feat)
# 测试侧特征 = DUO141 的时长列（已构建、可复现）
z=zipfile.ZipFile(r"D:\AI+钢铁1\求放过_DUO141_bf_tap_predict_round2.zip")
r=list(csv.reader(io.StringIO(z.read("result.csv").decode("utf-8-sig"))))[1:]
ids=[x[0] for x in r]; t_new=np.array([float(x[2]) for x in r])
XX=np.hstack([X,feat[:,None]]); XXE=np.hstack([XE,t_new[:,None]])
from tabpfn import TabPFNRegressor
t0=time.time()
mm=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
mm.fit(XX[cov],Y[cov,0]); iron=np.asarray(mm.predict(XXE),float).ravel()
np.save(str(OUT/"iron.npy"),iron)
iron_text=(KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").splitlines()
q=OUT/"result.csv"
with open(q,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,t_new): fh.write("%s,%.10f,%.10f\n"%(sid,ir,tv))
zz=r"D:\AI+钢铁1\求放过_MODEL_BOTH_141_bf_tap_predict_round2.zip"
with zipfile.ZipFile(zz,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
print("iron fit %.0fs mean %.2f | zip %s | inner %s"%(time.time()-t0,iron.mean(),
      hashlib.sha256(open(zz,'rb').read()).hexdigest(),haslib.sha256(open(q,'rb').read()).hexdigest() if False else hashlib.sha256(open(q,'rb').read()).hexdigest()),flush=True)
print("DONE",flush=True)