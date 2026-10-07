import sys, os, json, glob, csv, io, zipfile, hashlib, importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
oof={f:[] for f in FL}; full=[]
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
        fp=Z/"research"/d/("pred_%s_%s_full.npz"%(tag,seed))
        if ok and fp.exists():
            for f in FL: oof[f].append(v[f])
            with np.load(str(fp)) as z: full.append(z["pred"][:,1])
print("ofd=%d full=%d"%(len(oof["dev0"]),len(full)),flush=True)
def trim(A,q):
    A=np.sort(A,0); k=int(len(A)*q)
    return A[k:len(A)-k].mean(0) if k>0 else A.mean(0)
print("=== trim 扫描（pool列）===",flush=True)
best=None
for q in (0,0.02,0.05,0.10,0.15,0.20,0.25):
    g1=float(np.abs(trim(np.stack(oof["dev1"]),q)-Y[folds["dev1"],1]).mean())-float(np.abs(np.stack(oof["dev1"]).mean(0)-Y[folds["dev1"],1]).mean())
    g2=float(np.abs(trim(np.stack(oof["dev2"]),q)-Y[folds["dev2"],1]).mean())-float(np.abs(np.stack(oof["dev2"]).mean(0)-Y[folds["dev2"],1]).mean())
    tag="✅" if (g1<0 and g2<0) else ""
    print("  trim %.2f: dev1 %+.4f  dev2 %+.4f %s"%(q,g1,g2,tag),flush=True)
    if g1<0 and g2<0 and (best is None or g1+g2<best[0]): best=(g1+g2,q)
print("最佳 trim = %.2f"%(best[1] if best else 0),flush=True)
Q=best[1] if best else 0.10
pool_dep=trim(np.stack(full),Q)
tp=np.load(str(Z/"research"/"tabpfn"/"tabpfn_full.npy"))
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
ids=[r[0] for r in er[1:]]; iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
for w,tag in ((1.0,"TRIMPOOL"),(0.88,"TABPFN_TRIMPOOL_W12")):
    dep=w*pool_dep+(1-w)*tp if w<1 else pool_dep
    dep=dep-(dep.mean()-e235.mean())
    q=r"D:\AI+钢铁1\%s_result.csv"%tag; z=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%tag
    with open(q,"w",newline="",encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
    print("%-22s zip %s csv %s rms_vs_E235 %.4f"%(tag,hashlib.sha256(open(z,'rb').read()).hexdigest()[:24],
          hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()[:24],float(np.sqrt(((dep-e235)**2).mean()))),flush=True)
print("DONE",flush=True)