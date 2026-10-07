"""Dream-RSI v4: COMPLEMENTARY search. Reward = best blend of the candidate with the incumbent
RETRAINPOOL column on the same folds. The engine must find models that *fix* the pool, not copies of it.
Basis: pool arrays (125 keys, OOF<=M6+0.05) -> POOL_FOLD per fold; parent = 6-seed base mean."""
import os, sys, json, time, hashlib, glob, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"; OUT=Z/"research"/"dream_rsi_v4"; OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,r"Z:\driver")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FEATS=list(core.ALL_FEATURES)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
# ---- incumbent pool (RETRAINPOOL basis) per fold
B=r"Z:\research"; arrs={f:[] for f in FL}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(B+"\\"+d+r"\pool\*.npz")):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        vals={}
        ok=True
        for f in FL:
            q=p.replace("__dev0","__"+f) if "__dev0" in bn else p
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(folds[f]): ok=False;break
            vals[f]=a
        if not ok: continue
        # keep only arrays within +0.05s of M6 on their fold (same rule as the ticket)
        arrs.setdefault("_cand",[]).append(vals)
POOL={f:None for f in FL}
def _t_of(tag,seed,fold):
    for pp in [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"), Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]:
        q=pp/("%s__%s__%s.npz"%(tag,seed,fold))
        if q.exists():
            with np.load(q) as z: return z["time"]
    return None
P6={f:np.nanmean(np.stack([_t_of("base",s,f) for s in (260927,260928,260931,260932,260933,260934)]),axis=0) for f in FL}
keep=[]
for vals in arrs["_cand"]:
    m=np.mean([np.abs(vals[f]-y[folds[f],1]).mean() for f in FL])
    p6=np.mean([np.abs(P6[f]-y[folds[f],1]).mean() for f in FL])
    if m<=p6+0.05: keep.append(vals)
PM6={f:float(np.abs(P6[f]-y[folds[f],1]).mean()) for f in FL}
print("pool arrays kept %d | parent MAE %.4f"%(len(keep),np.mean(list(PM6.values()))),flush=True)
for f in FL: POOL[f]=np.mean(np.stack([v[f] for v in keep]),0)
PMAE={f:float(np.abs(POOL[f]-y[folds[f],1]).mean()) for f in FL}
print("POOL per fold:",{k:round(v,4) for k,v in PMAE.items()},"mean %.4f"%np.mean(list(PMAE.values())),flush=True)
# ---- genome machinery (same space as v3.1)
GRID={"width":[12,16,20,24,32],"depth":[1,2,3,4],"learning_rate":[0.0003,0.0005,0.001,0.002],
 "weight_decay":[0.0,0.003,0.01,0.0186,0.03],"batch_size":[64,128,256],"epochs":[200,300,500],
 "min_epochs":[40,60,80,120],"patience":[20,40,60,200],"inner_fraction":[0.1,0.2,0.26,0.35],
 "aux_weight":[0.0,0.1,0.2,0.3],"mode":["median_mae","auxiliary_quantiles"],
 "mixup_alpha":[0.0,0.1,0.2],"input_noise":[0.0,0.01,0.03],"ema_decay":[0.0,0.99,0.995],
 "backbone":["mlp","additive"],"interaction_kind":["product","product_augmented"]}
BASE=json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
def _san(g):
    D2={"width":20,"depth":2,"epochs":300,"min_epochs":60,"patience":60,"batch_size":256,"inner_fraction":0.2,
        "learning_rate":0.0005,"weight_decay":0.01,"aux_weight":0.2,"mixup_alpha":0.0,"input_noise":0.0,"ema_decay":0.0}
    for k,dv in D2.items():
        v=g.get(k,dv)
        try: v=float(v)
        except Exception: v=float(dv)
        if not np.isfinite(v): v=float(dv)
        g[k]=v
    return g
def repair(g):
    g=_san({k:v for k,v in dict(g).items() if k in D.DEFAULTS}); g.setdefault("quantiles",[0.1,0.5,0.9])
    for k,v in BASE.items(): g.setdefault(k, list(v) if isinstance(v,list) else v)
    f=[s for s in dict.fromkeys(g.get("input_features") or []) if s in FEATS]
    g["input_features"]=f if len(f)>=2 else list(FEATS[:8])
    f=g["input_features"]
    if g.get("backbone")=="mlp": g["interaction_kind"]="product"; g["pair_names"]=[]
    else:
        g["backbone"]="additive"; P=[]; seen=set()
        for a,b in (g.get("pair_names") or []):
            if a in f and b in f and a!=b:
                kk=tuple(sorted((a,b)))
                if kk not in seen: seen.add(kk); P.append([a,b])
        g["pair_names"]=P
        if g.get("interaction_kind") not in ("product","bivariate","pair_attention","product_augmented"): g["interaction_kind"]="product_augmented"
        if g["interaction_kind"]!="product" and not P:
            if len(f)>=2:
                rs=np.random.RandomState(len(f)); a,b=rs.choice(f,size=2,replace=False); g["pair_names"]=[[str(a),str(b)]]
            else: g["interaction_kind"]="product"
    if g.get("mode") not in ("median_mae","auxiliary_quantiles"): g["mode"]="median_mae"
    if g["mode"]=="auxiliary_quantiles" and float(g.get("aux_weight",0))<=0: g["aux_weight"]=0.2
    g["inner_fraction"]=min(max(float(g.get("inner_fraction",0.2)),0.06),0.45)
    if float(g.get("min_epochs",60))>float(g.get("epochs",300)): g["min_epochs"]=max(20,int(float(g["epochs"])*0.25))
    for k in ("width","depth","epochs","min_epochs","patience","batch_size"): g[k]=int(g[k])
    for k in ("learning_rate","weight_decay","aux_weight","mixup_alpha","input_noise","ema_decay"): g[k]=float(g.get(k,0.0))
    g["target_scope"]="time"; g["family"]="distribution_neural"; return g
def gkey(g): return hashlib.sha1(json.dumps({k:(sorted(v) if isinstance(v,list) else v) for k,v in sorted(g.items())},sort_keys=True,default=str).encode()).hexdigest()[:12]
WEIGHTS=(0.25,0.5,0.75)
def evaluate(g,seed=340001):
    cfg=repair(g); t0=time.time(); solo=[]; blend=[]; corr=[]
    try:
        for f in FL:
            va=folds[f]; mask=np.ones(len(x),bool); mask[va]=False
            pred,meta=D.fit_predict(cfg,x[mask],y[mask],x[va],seed=seed,feature_names=FEATS)
            P=np.asarray(pred[:,1],float); T=y[va,1]; Q=POOL[f]
            solo.append(float(np.abs(P-T).mean()))
            best=9e9
            for w in WEIGHTS:
                best=min(best,float(np.abs(w*P+(1-w)*Q-T).mean()))
            blend.append(best)
            corr.append(float(np.corrcoef(P-T,Q-T)[0,1]))
    except Exception as e:
        return {"solo":9.9,"blend":9.9,"corr":1.0,"seconds":0.0,"status":"invalid:"+str(e)[:50]}
    return {"solo":float(np.mean(solo)),"blend":float(np.mean(blend)),"corr":float(np.mean(corr)),"seconds":float(time.time()-t0),"status":"ok"}
def rand_genome(rng):
    g={k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}
    for k,v in GRID.items(): g[k]=v[int(rng.randint(len(v)))]
    k=int(rng.randint(6,15)); g["input_features"]=[str(s) for s in rng.choice(FEATS,size=k,replace=False)]
    g["pair_names"]=[[str(a),str(b)] for a,b in [rng.choice(g["input_features"],size=2,replace=False) for _ in range(int(rng.randint(1,4)))]]
    return repair(g)
def mutate(g,rng,nm=None):
    g={k:(list(v) if isinstance(v,list) else v) for k,v in repair(g).items()}; nm=nm or int(rng.randint(1,4))
    for _ in range(nm):
        c=rng.random()
        if c<0.6:
            k=list(GRID.keys())[int(rng.randint(len(GRID)))]; opts=[o for o in GRID[k] if o!=g.get(k)] or list(GRID[k]); g[k]=opts[int(rng.randint(len(opts)))]
        elif c<0.85:
            f=list(g["input_features"]); used=set(f); free=[s for s in FEATS if s not in used]
            if f and (not free or rng.random()<0.4): f.remove(f[int(rng.randint(len(f)))])
            elif free: f.append(free[int(rng.randint(len(free)))])
            g["input_features"]=f
        else:
            f=g["input_features"]
            if len(f)>=2:
                a,b=rng.choice(f,size=2,replace=False)
                if g["pair_names"] and rng.random()<0.5: g["pair_names"][int(rng.randint(len(g["pair_names"])))]=[str(a),str(b)]
                else: g["pair_names"].append([str(a),str(b)])
    return repair(g)
def crossover(a,b,rng):
    a=repair(a); b=repair(b); g={}
    for k in set(a)|set(b):
        v=a.get(k,b.get(k)); g[k]=list(v) if isinstance(v,list) else v
    return repair(g)
def gvec(g):
    g=repair(g); v=[float(g[k]) for k in ("width","depth","learning_rate","weight_decay","batch_size","epochs","min_epochs","patience","inner_fraction","aux_weight","mixup_alpha","input_noise","ema_decay")]
    v+=[1.0 if g["mode"]=="auxiliary_quantiles" else 0.0, 1.0 if g["backbone"]=="mlp" else 0.0, 1.0 if g["interaction_kind"]!="product" else 0.0, float(len(g["input_features"])), float(len(g["pair_names"]))]
    for s in FEATS: v.append(1.0 if s in g["input_features"] else 0.0)
    for s in FEATS: v.append(1.0 if any(s in p for p in g["pair_names"]) else 0.0)
    return np.array(v)
# seeds: engine's own best from v3 + two controls
prev=[]
led=Z/"research"/"dream_rsi_v3"/"ledger31.jsonl"
if led.exists():
    for l in led.read_text(encoding="utf-8").splitlines():
        try: prev.append(json.loads(l))
        except Exception: pass
prev=[p for p in prev if float(p.get("reward",9.9))<9.0]; prev.sort(key=lambda r: float(r["reward"]))
SEEDS=[repair(p["genome"]) for p in prev[:4]]+[repair({k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()})]
LED=OUT/"ledger.jsonl"; hist=[]
if LED.exists():
    for l in LED.read_text(encoding="utf-8").splitlines():
        try: hist.append(json.loads(l))
        except Exception: pass
seen={h["key"] for h in hist}
elites=[dict(h) for h in sorted([h for h in hist if h.get("status")=="ok"],key=lambda h:float(h["reward"]))[:8]]
rng=np.random.RandomState(777); N=int(sys.argv[1]) if len(sys.argv)>1 else 40; CAP=float(sys.argv[2]) if len(sys.argv)>2 else 2200.0
def surrogate():
    if len(hist)<8: return None
    X=np.stack([gvec(h["genome"]) for h in hist]); r=np.array([float(h["reward"]) for h in hist])
    ok=np.isfinite(r)&(r<9.0)
    if ok.sum()<8: return None
    X=X[ok]; r=r[ok]; mu=X.mean(0); sd=X.std(0); sd[sd==0]=1
    A=np.hstack([(X-mu)/(sd+1e-9),np.ones((len(X),1))]); pr=[]
    for al in (0.3,1.0,3.0): pr.append(A@np.linalg.solve(A.T@A+al*np.eye(A.shape[1]),A.T@r))
    return {"mu":mu,"sd":sd,"preds":np.stack(pr)}
def util(sur,g,beta):
    if sur is None: return 0.0
    try:
        v=gvec(g)
        if len(v)!=len(sur["mu"]): return 0.0
        v=np.concatenate([(v-sur["mu"])/(sur["sd"]+1e-9),[1.0]]); p=sur["preds"]@v
        return float(p.mean()-beta*p.std())
    except Exception: return 0.0
P0=float(np.mean(list(PMAE.values())))
log=open(LED,"a",encoding="utf-8"); t_start=time.time()
print("incumbent pool mean MAE %.4f -> reward = blend_best - %.4f (negative = pool improved)"%(P0,P0),flush=True)
for t in range(N):
    if time.time()-t_start>CAP: print("TIME CAP",flush=True); break
    if t<len(SEEDS): g=SEEDS[t]; op="seed%d"%t
    else:
        sur=surrogate(); beta=float(np.clip(0.8-0.01*t,0.15,0.8)); cands=[]; cops=[]
        for _ in range(24):
            ch=np.random.RandomState(int(rng.randint(1<<30))); c=ch.random()
            if c<0.12 or not elites: g2=rand_genome(ch); o="random"
            elif c<0.78: g2=mutate(elites[int(ch.randint(len(elites)))]["genome"],ch); o="mutate"
            else: g2=crossover(elites[int(ch.randint(len(elites)))]["genome"],elites[int(ch.randint(len(elites)))]["genome"],ch); o="cross"
            cands.append(g2); cops.append(o)
        us=[util(sur,g2,beta) for g2 in cands]; i=int(np.argmax(us)); g=cands[i]; op="dream:"+cops[i]
    k=gkey(g)
    if k in seen:
        g=mutate(g,rng,2); k=gkey(g)
        if k in seen: continue
    seen.add(k)
    r=evaluate(g); rw=r["blend"]-P0
    rec={"t":t,"key":k,"op":op,"reward":rw,"solo":r["solo"],"blend":r["blend"],"corr":r["corr"],"seconds":r["seconds"],"status":r["status"],"genome":g}
    hist.append(rec); log.write(json.dumps(rec,default=str)+"\n"); log.flush()
    elites=[dict(h) for h in sorted([h for h in hist if h.get("status")=="ok"],key=lambda h:float(h["reward"]))[:8]]
    print("[%3d] %-15s r=%+.4f solo=%.4f blend=%.4f corr=%.3f (%.0fs) best=%+.4f"%(t,op,rw,r["solo"],r["blend"],r["corr"],r["seconds"],float(elites[0]["reward"]) if elites else 9.9),flush=True)
json.dump({"elites":elites,"pool_mean":P0},open(OUT/"elites.json","w"),default=str,indent=1)
print("TOP:",flush=True)
for e in elites[:6]:
    gm=repair(e["genome"]); print("  r=%+.4f blend=%.4f solo=%.4f corr=%.3f %s w=%d d=%d lr=%s wd=%s if=%.2f mode=%s aux=%.1f mix=%.1f noise=%.2f feats=%d pairs=%d"%(
      float(e["reward"]),e["blend"],e["solo"],e["corr"],e["key"],gm["width"],gm["depth"],gm["learning_rate"],gm["weight_decay"],gm["inner_fraction"],gm["mode"],gm["aux_weight"],gm["mixup_alpha"],gm["input_noise"],len(gm["input_features"]),len(gm["pair_names"])))