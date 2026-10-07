"""Empirical provenance check: regenerate a SAMPLE of the 141 caches from the recorded generator
scripts (train_cfg.py / train_x.py CFG dicts) + current inputs, and compare BITWISE with the cache."""
import os,sys,json,glob,hashlib,importlib.util,importlib.machinery,time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); B=Z/"research"
def sha(p,n=1<<20):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        while True:
            b=f.read(n)
            if not b: break
            h.update(b)
    return h.hexdigest()
def loadmod(name,path):
    src=Path(path).read_text(encoding="utf-8"); m=importlib.util.module_from_spec(importlib.machinery.ModuleSpec(name,None)); m.__dict__["__name__"]=name
    code=compile(src,str(path),"exec")
    g={"__name__":name,"__file__":str(path)}
    exec(code,g); return g
CFG=loadmod("tcfg", r"Z:\driver\train_cfg.py")
XF =loadmod("tx",   r"Z:\driver\train_x.py")
def load_d(name,path):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); sys.modules[name]=m; s.loader.exec_module(m); return m
D=load_d("distc", Z/"driver"/"distribution_x.py"); core=load_d("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float); xe=te[core.ALL_FEATURES].to_numpy(float)
FE=list(core.ALL_FEATURES)
gens={"train_cfg.py":sha(r"Z:\driver\train_cfg.py"),"train_x.py":sha(r"Z:\driver\train_x.py"),
      "distribution_x.py":sha(r"Z:\driver\distribution_x.py"),"recipe.json":sha(CODE/"recipe.json"),
      "data_io.py":sha(CODE/"data_io.py")}
print("generator/code hashes:"); [print("   %-20s %s"%(k,v[:24])) for k,v in gens.items()]
BASEc=CFG.get("BASE",{}); CFGc=CFG.get("CFG",{}); CFGx=XF.get("VAR",{}); BASEx=XF.get("BASE",{})
def sample(fam, tags, n=3):
    out=[]
    for t in tags:
        fs=sorted(glob.glob(str(B/fam/"pred_%s_*_full.npz"%t)))
        for p in fs[:n]: out.append((t,os.path.basename(p)[5:-9].split("_")[-1],p))
    return out[:n] if False else out
samples=[]
for t in ("c8","c10","o1"):
    for p in sorted(glob.glob(str(B/"cfgpool"/("pred_%s_*_full.npz"%t))))[:1]: samples.append(("cfgpool",t,os.path.basename(p)[5:-9].split("_")[-1],p))
for t in ("x1","x2","x3"):
    for p in sorted(glob.glob(str(B/"xpool"/("pred_%s_*_full.npz"%t))))[:1]: samples.append(("xpool",t,os.path.basename(p)[5:-9].split("_")[-1],p))
print("sample members: %s"%[(s[0],s[1],s[2]) for s in samples])
res=[]
for fam,tag,seed,p in samples:
    cfg=dict(BASEc if fam=="cfgpool" else BASEx); cfg.update((CFGc if fam=="cfgpool" else CFGx)[tag])
    t0=time.time(); pred,meta=D.fit_predict(cfg,x,y,xe,seed=int(seed),feature_names=FE)
    new=np.asarray(pred[:,1],float)
    with np.load(p) as z: old=z["pred"][:,1]
    same = bool(np.array_equal(new,old)); md=float(np.abs(new-old).max())
    res.append({"family":fam,"tag":tag,"seed":seed,"bitwise_identical":same,"max_abs_diff":md,"seconds":time.time()-t0})
    print("  %-8s %-4s seed %-8s -> bitwise=%s max|d|=%.3e (%.0fs)"%(fam,tag,seed,same,md,time.time()-t0),flush=True)
ok=sum(1 for r in res if r["bitwise_identical"])
out={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"generator_hashes":gens,
     "sample_size":len(res),"bitwise_reproduced":ok,"results":res,
     "conclusion":"regeneration from recorded script+config+seed+current inputs reproduces the caches exactly" if ok==len(res) else "NOT fully reproducible: provenance gap is real"}
(Z/"research"/"dream_rsi_v7"/"PROVENANCE_SAMPLE_CHECK.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("\nBITWISE REPRODUCED %d/%d"%(ok,len(res)))