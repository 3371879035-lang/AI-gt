"""Fix pass: rebuild SPOUT with MATCHED member sets (125) and rebuild COMPL with a two-process
determinism check. Honest parent = the local T2 reconstruction (we have no local proxy for E235)."""
import os, sys, json, glob, csv, io, zipfile, hashlib, time, importlib.util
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
rows=list(csv.DictReader(open(DATA/"train_samples.csv",encoding="utf-8-sig"))); sp_tr=np.array([int(r["spout_no"]) for r in rows])
tes=list(csv.DictReader(open(DATA/"test_samples.csv",encoding="utf-8-sig"))); sp_te=np.array([int(r["spout_no"]) for r in tes])
# ---- 125-key set (OOF + full), matched for local and deployment
def t_of(tag,seed,fold):
    for p in [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"), Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]:
        q=p/("%s__%s__%s.npz"%(tag,seed,fold))
        if q.exists():
            with np.load(q) as z: return z["time"]
    return None
BIG={}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(r"Z:\research"+"\\"+d+r"\pool\*.npz")):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        vals={}; ok=True
        for f in FL:
            q=p.replace("__dev0","__"+f) if "__dev0" in bn else p
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(folds[f]): ok=False;break
            vals[f]=a
        if ok: BIG[(d,bn.split("__")[0],bn.split("__")[1])]=vals
FULL={}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(r"Z:\research"+"\\"+d+r"\pred_*_full.npz")):
        z=np.load(p)
        if "pred" not in z.files or z["pred"].shape!=(322,2): continue
        base=os.path.basename(p)[5:-9]; parts=base.split("_")
        FULL[(d,"_".join(parts[:-1]),parts[-1])]=z["pred"][:,1]
USE=sorted([k for k in BIG if k in FULL])
print("matched member set (OOF+full): %d"%len(USE),flush=True)
P125={f:np.mean(np.stack([BIG[k][f] for k in USE]),0) for f in FL}
PDEP=np.mean(np.stack([FULL[k] for k in USE]),0)
MS=None
import verified_eval as VE
SUB=VE.SUB; yy=VE.y[SUB]; _a,_b,MEM,MDV,PARTS=VE._build()

T2=None  # not used; local parent = t2_s below
FC=np.full(len(x),-1); POS=np.full(len(x),-1)
for ci,f in enumerate(FL): FC[folds[f]]=ci; POS[folds[f]]=np.arange(len(folds[f]))
def to_sub(arrs):
    o=np.zeros(len(SUB))
    for ci,f in enumerate(FL):
        m=FC[SUB]==ci; o[m]=arrs[f][POS[SUB[m]]]
    return o
P125s=to_sub(P125)
# simpler: rebuild T2 on SUB via fold arrays
M6f={f:np.mean(np.stack([np.load(Z/"research"/"overnight_20260929_new"/"pool"/("base__%d__%s.npz"%(s,f)))["time"] for s in (260927,260928,260931,260932,260933,260934)]),axis=0) for f in FL}

mdv_s=MDV  # MDV already on SUB
m6_s=to_sub(M6f)
t2_s=0.5*mdv_s+0.5*m6_s
sp_s=sp_tr[SUB]
routed=np.where(sp_s==1, P125s, t2_s)
print("LOCAL (matched 125): pool125 %.4f | T2loc %.4f | routed %.4f (vs T2loc %+.4f)"%(
   np.abs(P125s-yy).mean(), np.abs(t2_s-yy).mean(), np.abs(routed-yy).mean(), np.abs(routed-yy).mean()-np.abs(t2_s-yy).mean()),flush=True)
for f in FL:
    m=FC[SUB]==FC[folds[f]][0]
    print("   %s: pool %.4f T2loc %.4f routed %.4f"%(f,np.abs(P125s[m]-yy[m]).mean(),np.abs(t2_s[m]-yy[m]).mean(),np.abs(routed[m]-yy[m]).mean()),flush=True)
# deployment + two-process determinism check for the T2/E235 column & pool column
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
ids=[r[0] for r in er[1:]]; iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
dep=np.where(sp_te==1, PDEP, e235); dep=dep-(dep.mean()-e235.mean())
p=r"D:\AI+钢铁1\SPOUTv2_result.csv"; z=r"D:\AI+钢铁1\求放过_RETRAINPOOL_SPOUTv2_bf_tap_predict_round2.zip"
with open(p,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(p,"result.csv")
print("SPOUTv2 zip %s"%hashlib.sha256(open(z,'rb').read()).hexdigest(),flush=True)
# COMPL determinism: two full refits of the v4-best genome in two subprocesses
import subprocess
g=sorted([json.loads(l) for l in (Z/"research"/"dream_rsi_v4"/"ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("status")=="ok"],key=lambda r:float(r["reward"]))[0]["genome"]
json.dump(g,open(Z/"research"/"dream_rsi_v4"/"best_genome.json","w"),default=str)
runner=Z/"driver"/"_compl_one_refit.py"
runner.write_text('''import os,sys,json,importlib.util\nfrom pathlib import Path\nimport numpy as np\nZ=Path("Z:/")\ndef load(n,p):\n    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m\nD=load("distc", Z/"driver"/"distribution_x.py")\ng=json.loads((Z/"research"/"dream_rsi_v4"/"best_genome.json").read_text())\nhdr=open(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_features.csv",encoding="utf-8").readline().strip().split(",")[1:]\nX=np.genfromtxt(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_features.csv",delimiter=",",skip_header=1)[:,1:]\nY=np.genfromtxt(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_samples.csv",delimiter=",",skip_header=1,usecols=(2,3))\nXE=np.genfromtxt(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"test_features.csv",delimiter=",",skip_header=1)[:,1:]\np,m=D.fit_predict(g,X,Y,XE,seed=340001,feature_names=list(hdr))\nnp.save(sys.argv[1], np.asarray(p[:,1],float))\nprint("saved",sys.argv[1],float(np.sum(p[:,1])))\n''',encoding="utf-8")
for i in (1,2):
    subprocess.run([sys.executable,"-X","utf8","-B",str(runner),str(Z/"research"/"dream_rsi_v4"/("refit%d.npy"%i))],check=True)
a=np.load(Z/"research"/"dream_rsi_v4"/"refit1.npy"); b=np.load(Z/"research"/"dream_rsi_v4"/"refit2.npy")
print("COMPL refit determinism: identical=%s max|d|=%.3e"%(np.array_equal(a,b),float(np.abs(a-b).max())),flush=True)
json.dump({"spoutv2_local_vs_T2loc":float(np.abs(routed-yy).mean()-np.abs(t2_s-yy).mean()),
           "compl_refit_identical":bool(np.array_equal(a,b))},open(Z/"research"/"dream_rsi_v4"/"fix_pass.json","w"),indent=1)
print("DONE",flush=True)