"""最终验证：① 重跑 MODEL_BOTH_141 的铁列（TabPFN low-skew + 141池OOF时长特征）→ 与 iron.npy 比对；
② 重跑 DUO141 组装 → 与其 zip 内 result.csv 比对。"""
import sys, os, json, glob, csv, io, zipfile, hashlib, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); KIT=Z/"REPRO_KIT_POOL141"; OUT=Z/"research"/"verify_final"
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
z=zipfile.ZipFile(r"D:\AI+钢铁1\求放过_DUO141_bf_tap_predict_round2.zip")
r=list(csv.reader(io.StringIO(z.read("result.csv").decode("utf-8-sig"))))[1:]
ids=[x[0] for x in r]; T=np.array([float(x[2]) for x in r])
XX=np.hstack([X,feat[:,None]]); XXE=np.hstack([XE,T[:,None]])
from tabpfn import TabPFNRegressor
t0=time.time()
mm=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
mm.fit(XX[cov],Y[cov,0]); iron=np.asarray(mm.predict(XXE),float).ravel()
old=np.load(str(Z/"research"/"both141"/"iron.npy"))
print("铁列重跑 max|d| = %.3e (%.0fs)"%(float(np.abs(iron-old).max()),time.time()-t0),flush=True)
buf=io.StringIO(); buf.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
for sid,ir,tv in zip(ids,iron,T): buf.write("%s,%.10f,%.10f\n"%(sid,ir,tv))
h=hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()
hz=hashlib.sha256(zipfile.ZipFile(r"D:\AI+钢铁1\求放过_MODEL_BOTH_141_bf_tap_predict_round2.zip").read("result.csv")).hexdigest()
print("重跑组装 sha256: %s"%h); print("提交包内  sha256: %s"%hz); print("=== MODEL_BOTH_141 从零重跑复现: %s"%(h==hz),flush=True)
# DUO141 组装比对
A=None
with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as zz: A=zz["pool"]
P=A.mean(0); S=np.sort(A,0); k=int(len(A)*0.15); Pt=S[k:len(A)-k].mean(0)
p25=np.load(str(Z/"research"/"tabpfn"/"tabpfn_full.npy")); p35=np.load(str(Z/"research"/"tabpfn"/"tabpfn35_full.npy"))
T2=0.86*Pt+0.10*p25+0.04*p35; T2=T2-(T2.mean()-T.mean())
h2=hashlib.sha256(("".join("")+"".join("")).encode()) if False else None
buf2=io.StringIO(); buf2.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
iron_text=(KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").splitlines()
for sid,ir,tv in zip(ids,iron_text,T2): buf2.write("%s,%s,%.10f\n"%(sid,ir,tv))
hh=hashlib.sha256(buf2.getvalue().encode("utf-8")).hexdigest()
print("DUO141 重组 sha256: %s vs 包内 %s -> %s"%(hh, hashlib.sha256(z.read("result.csv")).hexdigest(), hh==hashlib.sha256(z.read("result.csv")).hexdigest()),flush=True)
print("DONE",flush=True)