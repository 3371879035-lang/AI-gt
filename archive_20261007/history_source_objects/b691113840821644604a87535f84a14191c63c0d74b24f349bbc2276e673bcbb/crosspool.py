"""CROSS-WORKSPACE UNION POOL: my 141 retrained experts + codex cloud families (Codex1 C062/C063x2/C064/C093,
Codex2 V12/V13/V14/V18/PairedMean), validated on DEV(2065) and deployed on the 322 test rows."""
import os,sys,json,glob,csv,io,zipfile,hashlib,importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
ids_tr=[str(s) for s in tr["sample_id"]]; idx={s:i for i,s in enumerate(ids_tr)}
Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
COV=np.zeros(len(Y),bool)
for f in folds: COV[folds[f]]=True
DEV=np.where(COV)[0]
# ---- local: my pool arrays (141 keys) mapped onto DEV positions
mine={f:[] for f in FL}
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
        if ok and os.path.exists(str(Z/"research"/d/("pred_%s_%s_full.npz"%(tag,seed)))):
            for f in FL: mine[f].append(v[f])
print("my experts (matched oof+full): %d"%(len(mine["dev0"])),flush=True)
# ---- local: codex cloud families
CB=r"C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\final_steel_selection\inputs\oof_supplement"
cx={}
for fam in sorted(os.listdir(str(Path(CB)/"Codex1"))):
    d=Path(CB)/"Codex1"/fam
    if not d.is_dir(): continue
    v={}
    for f in FL:
        p=d/("%s_predictions.csv"%f)
        if not p.exists(): break
        rr=list(csv.DictReader(open(p,encoding="utf-8-sig"))); cols=list(rr[0].keys())
        key="sample_id" if "sample_id" in cols else cols[0]
        pc=[c for c in cols if "pred" in c.lower() and "time" in c.lower()] or [c for c in cols if "pred" in c.lower()]
        for r in rr:
            if r[key] in idx: v.setdefault(f,{})[idx[r[key]]]=float(r[pc[0]])
    if len(v)==3: cx["Codex1_"+fam]=v
for fam in sorted(os.listdir(str(Path(CB)/"Codex2"))):
    d=Path(CB)/"Codex2"/fam
    if not d.is_dir() or not (d/"dev0"/"prediction.npz").exists(): continue
    v={}
    for f in FL:
        z=np.load(d/f/"prediction.npz")
        for k,q in enumerate([str(x) for x in z["query_ids"]]):
            if q in idx: v.setdefault(f,{})[idx[q]]=float(z["prediction"][k])
    if len(v)==3: cx["Codex2_"+fam]=v
print("codex families loaded: %d -> %s"%(len(cx),list(cx))[:160],flush=True)
def fam_on_dev(v):
    o={f:np.full(len(folds[f]),np.nan) for f in FL}
    for f in FL:
        for ri,val in v.get(f,{}).items():
            pos=np.where(folds[f]==ri)[0]
            if len(pos): o[f][pos[0]]=val
    return o
mine_dev={f:np.mean(np.stack(mine[f]),0) for f in FL}
dev_mae=lambda preds: float(np.mean([np.abs(preds[f]-Y[folds[f],1]).mean() for f in FL]))
base_mine=dev_mae(mine_dev); print("LOCAL: my pool %.4f"%base_mine,flush=True)
rows=[("mine(141)",base_mine)]
allp={f:[mine_dev[f]] for f in FL}
for nm,v in cx.items():
    o=fam_on_dev(v)
    if any(np.isnan(o[f]).any() for f in FL): print("  skip %s (incomplete)"%nm,flush=True); continue
    m=dev_mae(o); rows.append((nm,m)); 
    for f in FL: allp[f].append(o[f])
    print("  +%-34s solo %.4f"%(nm,m),flush=True)
un={f:np.mean(np.stack(allp[f]),0) for f in FL}
print("\nUNION (equal weight, %d families incl. mine) MAE %.4f  (vs my pool %+.4f)"%(len(allp["dev0"]),dev_mae(un),dev_mae(un)-base_mine),flush=True)
# out-of-selection check: pick weights on dev0 rows only, evaluate on dev1+dev2
best=None
for w in np.arange(0,1.001,0.1):
    p={f:w*mine_dev[f]+(1-w)*np.mean(np.stack(allp[f][1:]),0) for f in FL}
    s=float(np.abs(p["dev0"]-Y[folds["dev0"],1]).mean())
    if best is None or s<best[1]: best=(w,s)
w=best[0]
p={f:w*mine_dev[f]+(1-w)*np.mean(np.stack(allp[f][1:]),0) for f in FL}
oos=float(np.mean([np.abs(p[f]-Y[folds[f],1]).mean() for f in ("dev1","dev2")]))
base_oos=float(np.mean([np.abs(mine_dev[f]-Y[folds[f],1]).mean() for f in ("dev1","dev2")]))
print("out-of-selection (w chosen on dev0=%.1f): union %.4f vs my pool %.4f -> %+.4f"%(w,oos,base_oos,oos-base_oos),flush=True)
# ---- deployment: my full preds + codex submission columns
FULLME=np.mean(np.stack([np.load(str(Z/"research"/d/("pred_%s_%s_full.npz"%(k.split("|")[0],k.split("|")[1]))))["pred"][:,1]
    for d in ["x"] for k in []]),0) if False else None
fulls=[]
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        fp=Z/"research"/d/("pred_%s_%s_full.npz"%(tag,seed))
        if fp.exists():
            with np.load(str(fp)) as z: fulls.append(z["pred"][:,1])
print("deployment: my full preds %d"%len(fulls),flush=True)
mine_dep=np.mean(np.stack(fulls),0)
codex_dep=[]
for p in [r"D:\AI+钢铁2\releases\recommended_five_20261001\01_C063_Bilinear\求放过_bf_tap_predict_round2.zip",
          r"D:\AI+钢铁2\releases\recommended_five_20261001\04_C064_AttentionPC\求放过_bf_tap_predict_round2.zip",
          r"D:\AI+钢铁2\releases\recommended_five_20261001\03_C062_Attention\求放过_bf_tap_predict_round2.zip",
          r"D:\AI+钢铁2\releases\recommended_five_20261001\02_C063xC064_EqualBlend\求放过_bf_tap_predict_round2.zip",
          r"D:\AI+钢铁2\releases\recommended_five_20261001\05_C093_TargetScoreTangent\求放过_bf_tap_predict_round2.zip",
          r"C:\Users\huani\Desktop\AI+钢铁云\01_可直接提交\历史_01_Codex2_PairedMean_Product_PC.zip"]:
    if not os.path.exists(p): print("  miss",os.path.basename(p)); continue
    with zipfile.ZipFile(p) as z: r=list(csv.reader(io.StringIO(z.read("result.csv").decode("utf-8-sig"))))[1:]
    codex_dep.append(np.array([float(x[2]) for x in r])); print("  dep +%s"%os.path.basename(p)[:44],flush=True)
print("codex deployment columns: %d"%len(codex_dep),flush=True)
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
ids=[r[0] for r in er[1:]]; iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
dep=np.mean(np.stack([mine_dep]+codex_dep),0); dep=dep-(dep.mean()-e235.mean())
print("deployment union: mean|d| vs my pool %.4f | rms vs my pool %.4f | vs E235 mean|d| %.4f rms %.4f"%(
    np.abs(dep-mine_dep).mean(),float(np.sqrt(((dep-mine_dep)**2).mean())),np.abs(dep-e235).mean(),float(np.sqrt(((dep-e235)**2).mean()))),flush=True)
q=r"D:\AI+钢铁1\CROSSPOOL_result.csv"; zz=r"D:\AI+钢铁1\求放过_CROSSPOOL_bf_tap_predict_round2.zip"
with open(q,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
with zipfile.ZipFile(zz,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
print("\nZIP %s\n  zip %s\n  csv %s"%(zz,hashlib.sha256(open(zz,'rb').read()).hexdigest(),hashlib.sha256(zipfile.ZipFile(zz).read("result.csv")).hexdigest()),flush=True)
print("DONE",flush=True)