import sys, numpy as np, json, csv, importlib.util, os
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts")
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
FL=("dev0","dev1","dev2")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float)
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("valid_idx","pred","parent","truth")}
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
def col_pool_med(f): return np.median(np.vstack([P141[f],P40[f]]),0)
def col_pool_mean(f): return P141[f].mean(0)
def col_p25(f): return np.load(str(Z/"research"/"tabpfn"/("tabpfn_%s.npy"%f)))
def wmf(p,f):
    y=E[f]["truth"][:,1]; return float(np.abs(p-y).sum()/np.abs(y).sum())
def lev(t,f,ref):  # level-neutral alignment to reference column mean
    return t-(t.mean()-E[f]["pred"][:,1].mean() if ref is None else ref.mean())
rows=[]
def ev(name,fn,show=True):
    ds={}; amp={}
    for f in FL:
        b=E[f]["pred"][:,1]
        try: t=fn(f,b)
        except Exception as ex: return None
        t=lev(t,f,None)
        ds[f]=50.0*(wmf(b,f)-wmf(t,f)); amp[f]=float(np.abs(t-b).mean())
    r=(name,float(np.mean(list(ds.values()))),min(ds.values()),ds,float(np.mean(list(amp.values()))))
    rows.append(r)
    if show: print("%-30s mean %+8.4f min %+8.4f | %s | amp %.4f s"%(name,r[1],r[2],{k:round(v,4) for k,v in ds.items()},r[4]))
    return r
print("=== A. amplify / shrink the E235 correction relative to parent ===")
for a in (1.05,1.1,1.2,1.35,1.5):
    ev("amp_x%.2f"%a, lambda f,b,a=a: E[f]["parent"][:,1]+a*(b-E[f]["parent"][:,1]))
for b0 in (0.05,0.1,0.2,0.3):
    ev("shrink_to_parent_%.2f"%b0, lambda f,b,b0=b0: (1-b0)*b+b0*E[f]["parent"][:,1])
print("=== B. blend E235 with pool columns (level-neutral) ===")
for w in (0.05,0.10,0.20,0.35):
    ev("blend_poolmed_%.2f"%w, lambda f,b,w=w: (1-w)*b+w*col_pool_med(f))
    ev("blend_poolmean_%.2f"%w, lambda f,b,w=w: (1-w)*b+w*col_pool_mean(f))
print("=== C. blend E235 with TabPFN partner (level-neutral) ===")
for w in (0.05,0.10,0.20):
    ev("blend_p25_%.2f"%w, lambda f,b,w=w: (1-w)*b+w*col_p25(f))
print("=== D. leave-one-fold-out residual refinement (LightGBM), candidate = E235 + alpha*rhat ===")
import lightgbm as lgb
def make_feats(f):
    e=E[f]; va=e["valid_idx"]; pos={v:i for i,v in enumerate(va)}
    Xv=X[va]; par=e["parent"]; cur=e["pred"]
    F=np.hstack([Xv,par[:,[1]],cur[:,[1]],(cur-par)[:,[1]]])
    return F
Fe={f:make_feats(f) for f in FL}
for tgt in ("resid",):
    for alpha in (0.1,0.2,0.3,0.5):
        pr={}
        for f in FL:
            others=[g for g in FL if g!=f]
            Xt=np.vstack([Fe[g] for g in others]); yt=np.concatenate([(E[g]["truth"][:,1]-E[g]["pred"][:,1]) for g in others])
            m=lgb.LGBMRegressor(objective="regression_l1",n_estimators=500,learning_rate=0.03,num_leaves=31,min_child_samples=20,n_jobs=4,random_state=7,verbose=-1)
            m.fit(Xt,yt); pr[f]=m.predict(Fe[f])
        ev("resid_lgb_a%.2f"%alpha, lambda f,b,alpha=alpha,pr=pr: b+alpha*pr[f])
print()
best=[r for r in rows if r[2]>0]
best.sort(key=lambda r:-r[2])
print("=== all-fold-positive candidates (sorted by worst fold) ===")
for r in best[:12]: print("  %-30s mean %+8.4f min %+8.4f amp %.4f s  %s"%(r[0],r[1],r[2],r[4],{k:round(v,4) for k,v in r[3].items()}))
json.dump([{"name":r[0],"mean":r[1],"min":r[2],"per_fold":{k:float(v) for k,v in r[3].items()},"amp":r[4]} for r in rows],open(r"Z:\research\e235_perturb.json","w"),indent=1)
print("saved Z:\\research\\e235_perturb.json")