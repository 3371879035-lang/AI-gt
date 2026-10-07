"""从零重跑 MODEL_BOTH：重新执行 TabPFN 推理（2.5 为时长列、3.5 为时长列、low-skew 为铁列）+ 重新组装，
并与已生成票的 inner csv 做逐位比对。"""
import sys, os, glob, json, csv, io, zipfile, hashlib, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"REPRO_VERIFY_BOTH"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
from tabpfn import TabPFNRegressor
# 1) 池的 423 专家列（用今天已验证可复现的 141 个 + 其余缓存；这里直接从固化输入重建）
files=[]
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pred_*_full.npz"))):
        with np.load(p) as z:
            if "pred" in z.files and z["pred"].shape==(322,2): files.append(z["pred"][:,1])
S=np.sort(np.stack(files),0); k=int(len(files)*0.15); pool_trim=S[k:len(files)-k].mean(0)
# 2) 时长列：TabPFN 2.5 + 3.5（重跑）
t0=time.time()
m25=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_default.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
m25.fit(X,Y[:,1]); p25=np.asarray(m25.predict(XE,output_type="median"),float).ravel()
print("2.5 rerun %.0fs | vs saved max|d|=%.3e"%(time.time()-t0,np.abs(p25-np.load(str(Z/'research/tabpfn/tabpfn_full.npy'))).max()),flush=True)
t0=time.time()
m35=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v3.5-20260909.safetensors", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
m35.fit(X,Y[:,1]); p35=np.asarray(m35.predict(XE,output_type="median"),float).ravel()
print("3.5 rerun %.0fs | vs saved max|d|=%.3e"%(time.time()-t0,np.abs(p35-np.load(str(Z/'research/tabpfn/tabpfn35_full.npy'))).max()),flush=True)
T=0.86*pool_trim+0.10*p25+0.04*p35
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
ids=[r[0] for r in er[1:]]; e235t=np.array([float(r[2]) for r in er[1:]])
T=T-(T.mean()-e235t.mean())
# 3) 铁列：low-skew + （训练侧池 OOF 时长特征 / 测试侧=上面的 T）
oof={f:[] for f in ("dev0","dev1","dev2")}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for q in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(q)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        v={}; ok=True
        for f in ("dev0","dev1","dev2"):
            w=os.path.join(os.path.dirname(q),"%s__%s__%s.npz"%(tag,seed,f))
            if not os.path.exists(w): ok=False; break
            a=np.load(w)["time"]
            if len(a)!=len(np.asarray(json.loads((Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/PROTOCOL.json"%f)).read_text(encoding='utf-8'))["fold"]["valid"])): ok=False; break
            v[f]=a
        if ok:
            for f in v: oof[f].append(v[f])
folds={f:np.asarray(json.loads((Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/PROTOCOL.json"%f)).read_text(encoding='utf-8'))["fold"]["valid"]) for f in ("dev0","dev1")}
feat=np.full(len(X),np.nan)
for f in folds: feat[folds[f]]=np.mean(np.stack(oof[f]),0)
cov=np.isfinite(feat)
XX=np.hstack([X,feat[:,None]]); XXE=np.hstack([XE,T[:,None]])
t0=time.time()
mm=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
mm.fit(XX[cov],Y[cov,0]); iron=np.asarray(mm.predict(XXE),float).ravel()
print("iron rerun %.0fs | vs saved max|d|=%.3e"%(time.time()-t0,np.abs(iron-np.load(str(Z/'research/final_build/iron_v2.npy'))).max()),flush=True)
# 4) 组装并与已生成票比对
buf=io.StringIO(); buf.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
for sid,ir,tv in zip(ids,iron,T): buf.write("%s,%.10f,%.10f\n"%(sid,ir,tv))
h=hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()
z=zipfile.ZipFile(r"D:\AI+钢铁1\求放过_MODEL_BOTH_bf_tap_predict_round2.zip")
hz=hashlib.sha256(z.read("result.csv")).hexdigest()
print("重跑组装 sha256: %s"%h); print("已生成票 sha256: %s"%hz); print("=== 从零重跑复现: %s"%(h==hz),flush=True)
print("DONE",flush=True)