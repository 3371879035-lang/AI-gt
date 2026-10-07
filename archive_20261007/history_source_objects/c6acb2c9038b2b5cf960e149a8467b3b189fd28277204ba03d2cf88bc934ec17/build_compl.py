import os, sys, json, time, csv, io, zipfile, hashlib, importlib.util, glob
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
te=core.read_test(DATA); xe=te[core.ALL_FEATURES].to_numpy(float)
FEATS=list(core.ALL_FEATURES)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
# pool columns per fold (same 125-array rule)
B=r"Z:\research"; keep=[]
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(B+"\\"+d+r"\pool\*.npz")):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        vals={}; ok=True
        for f in FL:
            q=p.replace("__dev0","__"+f) if "__dev0" in bn else p
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(folds[f]): ok=False;break
            vals[f]=a
        if ok: keep.append(vals)
POOL={f:np.mean(np.stack([v[f] for v in keep]),0) for f in FL}
# best complementary genome from v4
led=Z/"research"/"dream_rsi_v4"/"ledger.jsonl"
recs=[json.loads(l) for l in led.read_text(encoding="utf-8").splitlines() if l.strip()]
best=sorted([r for r in recs if r.get("status")=="ok"], key=lambda r: float(r["reward"]))[0]
g=best["genome"]; print("genome t=%s key=%s reward=%+.4f"%(best["t"],best["key"],float(best["reward"])),flush=True)
print("fold verification (solo vs blend w):",flush=True)
solo=[]; bl={0.25:[],0.5:[],0.75:[]}
for f in FL:
    va=folds[f]; mask=np.ones(len(x),bool); mask[va]=False
    pred,meta=D.fit_predict(g,x[mask],y[mask],x[va],seed=340001,feature_names=FEATS)
    P=np.asarray(pred[:,1],float); T=y[va,1]; Q=POOL[f]
    solo.append(float(np.abs(P-T).mean()))
    line="  %s solo %.4f pool %.4f"%(f,solo[-1],np.abs(Q-T).mean())
    for w in (0.25,0.5,0.75):
        v=float(np.abs(w*P+(1-w)*Q-T).mean()); bl[w].append(v); line+=" | w%.2f %.4f"%(w,v)
    print(line,flush=True)
print("  MEAN solo %.4f pool %.4f"%(np.mean(solo),np.mean([np.abs(POOL[f]-y[folds[f],1]).mean() for f in FL])),flush=True)
for w in (0.25,0.5,0.75): print("  MEAN blend w=%.2f -> %.4f"%(w,np.mean(bl[w])),flush=True)
W=float(min(bl, key=lambda k: np.mean(bl[k]))); print("chosen w =",W,flush=True)
# deploy: candidate full model on 322 test rows
pred,meta=D.fit_predict(g,x,y,xe,seed=340001,feature_names=FEATS)
cand=np.asarray(pred[:,1],float)
# incumbent RETRAINPOOL deployment column
with open(r"D:\AI+钢铁1\RETRAINPOOL_result.csv",encoding="utf-8") as fh: rr=list(csv.reader(fh))[1:]
ids=[r[0] for r in rr]; pool_dep=np.array([float(r[2]) for r in rr])
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
eids=[r[0] for r in er[1:]]; iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
assert ids==eids, "id order mismatch"
dep=W*cand+(1-W)*pool_dep; dep=dep-(dep.mean()-e235.mean())
print("deploy: mean|d| vs pool %.4f | rms vs pool %.4f | vs E235 mean|d| %.4f rms %.4f"%(
  np.abs(dep-pool_dep).mean(), float(np.sqrt(((dep-pool_dep)**2).mean())), np.abs(dep-e235).mean(), float(np.sqrt(((dep-e235)**2).mean()))),flush=True)
p=r"D:\AI+钢铁1\RETRAINPOOL_COMPL_result.csv"; z=r"D:\AI+钢铁1\求放过_RETRAINPOOL_COMPL_bf_tap_predict_round2.zip"
with open(p,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(p,"result.csv")
hz=hashlib.sha256(open(z,'rb').read()).hexdigest(); hi=hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()
r2=list(csv.reader(io.StringIO(zipfile.ZipFile(z).read("result.csv").decode("utf-8-sig"))))
ok=len(r2)==323 and [x2[0] for x2 in r2[1:]]==ids and [x2[1] for x2 in r2[1:]]==iron
print("ZIP %s\n    zip %s\n    csv %s\n    QA %s"%(z,hz,hi,ok),flush=True)