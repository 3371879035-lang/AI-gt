"""TabPFN v2.5 evaluation on our fold protocol: time + iron, median & mean outputs, CPU."""
import os,sys,json,time,importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"tabpfn"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
CH_T={}
for f in FL:
    p=(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f)) if f!="dev2" else (Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz")
    with np.load(p) as z: CH_T[f]=(z["baseline"] if "baseline" in z.files else z["pred"])[:,1]
PAR_T=float(np.mean([np.abs(CH_T[f]-Y[folds[f],1]).mean() for f in FL]))
print("time parent ref (T2loc proxy) %.4f"%PAR_T,flush=True)
from tabpfn import TabPFNRegressor
CKPT=r"Z:\models\tabpfn-v2.5-regressor-v2.5_default.ckpt"
res={}
for tgt,col,ref in (("time",1,PAR_T),):
    for ot in ("median","mean"):
        per=[]
        for f in FL:
            va=folds[f]; mask=np.ones(len(X),bool); mask[va]=False
            t0=time.time()
            m=TabPFNRegressor(model_path=CKPT, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
            m.fit(X[mask],Y[mask,col])
            p=m.predict(X[va], output_type=ot)
            mae=float(np.abs(p-Y[va,col]).mean()); per.append(mae)
            print("  %s %-6s %s MAE %.4f (%.0fs)"%(tgt,ot,f,mae,time.time()-t0),flush=True)
        res["%s_%s"%(tgt,ot)]={"per_fold":per,"mean":float(np.mean(per)),"vs_ref":float(np.mean(per))-ref}
        print("  == %s %-6s MEAN %.4f (%+.4f vs ref %.4f)"%(tgt,ot,np.mean(per),np.mean(per)-ref,ref),flush=True)
json.dump(res,open(OUT/"tabpfn_time.json","w"),indent=1)
print("DONE",flush=True)