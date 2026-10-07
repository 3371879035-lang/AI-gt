import sys, os, json, glob
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
import importlib.util
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
keys=json.loads((Z/"REPRO_KIT_POOL141"/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
old={f:[] for f in FOLDS}
for fam,tag,seed in keys:
    ok=True; v={}
    for f in FOLDS:
        p=Z/"research"/fam/"pool"/("%s__%s__%s.npz"%(tag,seed,f))
        if not p.exists(): ok=False;break
        a=np.load(str(p))["time"]
        if len(a)!=len(FOLDS[f]): ok=False;break
        v[f]=a
    if ok:
        for f in v: old[f].append(v[f])
new={f:[] for f in FOLDS}
for p in sorted(glob.glob(r"Z:\research\poolT_folds\t_*.npz")):
    f=os.path.basename(p)[:-4].split("__")[1]; new[f].append(np.load(p)["time"])
print("旧专家 %d | 新专家 %d"%(len(old["dev0"]),len(new["dev0"])),flush=True)
def wm(f,cols):
    P=np.mean(np.stack(cols),0); return float(np.abs(P-Y[FOLDS[f],1]).sum()/np.abs(Y[FOLDS[f],1]).sum())
o=[wm(f,old[f]) for f in ("dev1","dev2")]; n2=[wm(f,old[f]+new[f]) for f in ("dev1","dev2")]
allf=[wm(f,old[f]) for f in ("dev0","dev1","dev2")]; alln=[wm(f,old[f]+new[f]) for f in ("dev0","dev1","dev2")]
print("141 池 WMAPE dev0/1/2: %.6f %.6f %.6f"%(allf[0],allf[1],allf[2]))
print("181 池 WMAPE dev0/1/2: %.6f %.6f %.6f"%(alln[0],alln[1],alln[2]))
print("ΔS_local(三折平均) = %+.5f"%(100*0.5*float(np.mean(allf)-np.mean(alln))))