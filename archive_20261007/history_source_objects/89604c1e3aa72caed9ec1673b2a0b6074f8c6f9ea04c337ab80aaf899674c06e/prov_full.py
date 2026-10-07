"""FULL provenance verification: regenerate ALL 141 cached full-prediction members from the recorded
generator scripts (train_cfg.py CFG / train_x.py VAR) + seeds + current inputs, compare BITWISE."""
import os,sys,json,glob,hashlib,time,importlib.util,importlib.machinery,traceback
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); B=Z/"research"
OUT=B/"dream_rsi_v7"; LOG=open(OUT/"PROV_FULL.log","a",encoding="utf-8")
def sha(p,n=1<<20):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        while True:
            b=f.read(n)
            if not b: break
            h.update(b)
    return h.hexdigest()
def load_code(path,name):
    src=Path(path).read_text(encoding="utf-8"); g={"__name__":name,"__file__":str(path)}
    exec(compile(src,str(path),"exec"),g); return g
CFGm=load_code(r"Z:\driver\train_cfg.py","tcfg"); Xm=load_code(r"Z:\driver\train_x.py","tx")
def load_mod(name,path):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); sys.modules[name]=m; s.loader.exec_module(m); return m
D=load_mod("distc", Z/"driver"/"distribution_x.py"); core=load_mod("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float); xe=te[core.ALL_FEATURES].to_numpy(float)
FE=list(core.ALL_FEATURES)
CFGc,BASEc=CFGm["CFG"],dict(CFGm["BASE"]); CFGx,BASEx=CFGm.get("VAR",{}),None; CFGx,BASEx=Xm["VAR"],dict(Xm["BASE"])
items=[]
for fam,cfgmap,base in (("cfgpool",CFGc,BASEc),("xpool",CFGx,BASEx)):
    for p in sorted(glob.glob(str(B/fam/"pred_*_full.npz"))):
        bn=os.path.basename(p)[5:-9]; parts=bn.split("_"); tag="_".join(parts[:-1]); seed=parts[-1]
        if tag in cfgmap: items.append((fam,tag,seed,p,cfgmap,base))
print("members to verify: %d"%len(items),flush=True); LOG.write("START %s members=%d\n"%(time.strftime("%H:%M:%S"),len(items))); LOG.flush()
res=[]; ok=0
for i,(fam,tag,seed,p,cfgmap,base) in enumerate(items):
    try:
        cfg=dict(base); cfg.update(cfgmap[tag])
        pred,meta=D.fit_predict(cfg,x,y,xe,seed=int(seed),feature_names=FE)
        new=np.asarray(pred[:,1],float)
        with np.load(p) as z: old=z["pred"][:,1]
        same=bool(np.array_equal(new,old)); md=float(np.abs(new-old).max())
    except Exception as e:
        same=False; md=float("nan"); print("  EXC %s %s %s: %s"%(fam,tag,seed,e),flush=True)
    ok+=same
    res.append({"family":fam,"tag":tag,"seed":seed,"bitwise":same,"max_abs_diff":md})
    print("[%3d/%3d] %-8s %-6s %-8s bitwise=%s max|d|=%.2e"%(i+1,len(items),fam,tag,seed,same,md),flush=True)
    LOG.write("%s %s %s %s %.3e\n"%(fam,tag,seed,same,md)); LOG.flush()
summary={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"members":len(items),
         "bitwise_reproduced":ok,"failures":[r for r in res if not r["bitwise"]],
         "generator_hashes":{"train_cfg.py":sha(r"Z:\driver\train_cfg.py"),"train_x.py":sha(r"Z:\driver\train_x.py"),
                             "distribution_x.py":sha(r"Z:\driver\distribution_x.py"),"recipe.json":sha(CODE/"recipe.json")}}
(OUT/"PROV_FULL.json").write_text(json.dumps(summary,indent=1),encoding="utf-8")
print("\nFULL PROVENANCE CHECK: %d/%d bitwise identical"%(ok,len(items)),flush=True)