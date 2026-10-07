"""Dream-RSI v3.1 - self-directed search over the recipe genome (fixed validator compliance)."""
import os, sys, json, time, hashlib, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT=Z/"research"/"dream_rsi_v3"; OUT.mkdir(parents=True, exist_ok=True)
LEDGER=OUT/"ledger31.jsonl"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
BASE=json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
tr=core.read_train(DATA)
x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FEATS=list(core.ALL_FEATURES)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
COVER=np.zeros(len(x),bool)
for f in folds: COVER[folds[f]]=True
HOLD=np.where(~COVER)[0]; DEV=np.where(COVER)[0]
FL=("dev0","dev1","dev2")
PARENT={}
def _t_of(tag,seed,fold):
    for p in [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"),
              Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]:
        q=p/("%s__%s__%s.npz"%(tag,seed,fold))
        if q.exists():
            with np.load(q) as z: return z["time"]
    return None
for f in FL: PARENT[f]=np.nanmean(np.stack([_t_of("base",s,f) for s in (260927,260928,260931,260932,260933,260934)]),axis=0)
PMAE={f:float(np.abs(PARENT[f]-y[folds[f],1]).mean()) for f in FL}
PREF=float(np.mean([PMAE[f] for f in FL]))
print("parent MAE/fold:",{k:round(v,4) for k,v in PMAE.items()},"| holdout rows",len(HOLD),flush=True)
GRID={"width":[12,16,20,24,32],"depth":[1,2,3,4],"learning_rate":[0.0005,0.001,0.002,0.003],
 "weight_decay":[0.0,0.001,0.003,0.01,0.03],"batch_size":[64,128,256,512],"epochs":[200,300,500],
 "min_epochs":[40,60,80,120],"patience":[20,40,60,200],"inner_fraction":[0.1,0.2,0.3,0.35,0.45],
 "aux_weight":[0.0,0.1,0.2,0.3,0.5],"mode":["median_mae","auxiliary_quantiles"],
 "mixup_alpha":[0.0,0.1,0.2],"input_noise":[0.0,0.01,0.03],"ema_decay":[0.0,0.99,0.995],
 "backbone":["mlp","additive"],"interaction_kind":["product","product_augmented"]}
def _san(g):
    D2={"width":16,"depth":2,"epochs":300,"min_epochs":80,"patience":40,"batch_size":256,
        "inner_fraction":0.2,"learning_rate":0.001,"weight_decay":0.003,"aux_weight":0.2,
        "mixup_alpha":0.0,"input_noise":0.0,"ema_decay":0.0}
    for k,dv in D2.items():
        v=g.get(k,dv)
        try: v=float(v)
        except Exception: v=float(dv)
        if v is None or not np.isfinite(v): v=float(dv)
        g[k]=v
    return g
def repair(g):
    g=_san({k:v for k,v in dict(g).items() if k in D.DEFAULTS}); g.setdefault("quantiles",[0.1,0.5,0.9])
    for k,v in BASE.items(): g.setdefault(k, list(v) if isinstance(v,list) else v)
    f=[s for s in dict.fromkeys(g.get("input_features") or []) if s in FEATS]
    if len(f)<2: f=[s for s in FEATS[:8]]
    g["input_features"]=f
    if g.get("backbone") not in ("mlp","additive"): g["backbone"]="additive"
    if g["backbone"]=="mlp":
        g["interaction_kind"]="product"; g["pair_names"]=[]
    else:
        pairs=[[a,b] for a,b in (g.get("pair_names") or []) if a in f and b in f and a!=b]
        seen=set(); P=[]
        for a,b in pairs:
            key=tuple(sorted((a,b)))
            if key not in seen: seen.add(key); P.append([a,b])
        g["pair_names"]=P
        if g.get("interaction_kind") not in ("product","bivariate","pair_attention","product_augmented"): g["interaction_kind"]="product_augmented"
        if g["interaction_kind"]!="product" and not P:
            if len(f)>=2: 
                rs=np.random.RandomState(len(f)); a,b=rs.choice(f,size=2,replace=False); g["pair_names"]=[[str(a),str(b)]]
            else: g["interaction_kind"]="product"
    if g.get("mode") not in ("median_mae","auxiliary_quantiles"): g["mode"]="median_mae"
    if g["mode"]=="auxiliary_quantiles" and float(g.get("aux_weight",0))<=0: g["aux_weight"]=0.2
    try: g["inner_fraction"]=float(g.get("inner_fraction",0.2))
    except Exception: g["inner_fraction"]=0.2
    g["inner_fraction"]=min(max(g["inner_fraction"],0.06),0.45)
    if float(g.get("min_epochs",60))>float(g.get("epochs",300)): g["min_epochs"]=max(20,int(float(g["epochs"])*0.25))
    for k in ("width","depth","epochs","min_epochs","patience","batch_size"): g[k]=int(g[k])
    for k in ("learning_rate","weight_decay","aux_weight","mixup_alpha","input_noise","ema_decay"): g[k]=float(g.get(k,0.0))
    g["target_scope"]="time"; g["family"]="distribution_neural"
    return g
def gkey(g): return hashlib.sha1(json.dumps({k:(sorted(v) if isinstance(v,list) else v) for k,v in sorted(g.items())},sort_keys=True,default=str).encode()).hexdigest()[:12]
def evaluate(g, seed=340001):
    t0=time.time(); cfg=repair(g); per=[]
    try:
        for f in FL:
            va=folds[f]; mask=np.ones(len(x),bool); mask[va]=False
            pred,meta=D.fit_predict(cfg,x[mask],y[mask],x[va],seed=seed,feature_names=FEATS)
            per.append(float(np.abs(np.asarray(pred[:,1],float)-y[va,1]).mean()))
    except Exception as e:
        return 9.9,[9.9]*3,float(time.time()-t0),"invalid:"+str(e)[:60]
    return float(np.mean(per)),per,float(time.time()-t0),"ok"
def rand_genome(rng):
    g={k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}
    for k,v in GRID.items(): g[k]=v[int(rng.randint(len(v)))]
    k=int(rng.randint(6,15)); g["input_features"]=[str(s) for s in rng.choice(FEATS,size=k,replace=False)]
    pairs=[]
    for _ in range(int(rng.randint(1,4))):
        a,b=rng.choice(g["input_features"],size=2,replace=False); pairs.append([str(a),str(b)])
    g["pair_names"]=pairs
    return repair(g)
def mutate(g,rng,nm=None):
    g={k:(list(v) if isinstance(v,list) else v) for k,v in repair(g).items()}
    nm=nm or int(rng.randint(1,4))
    for _ in range(nm):
        c=rng.random()
        if c<0.6:
            k=list(GRID.keys())[int(rng.randint(len(GRID)))]
            opts=[o for o in GRID[k] if o!=g.get(k)] or list(GRID[k]); g[k]=opts[int(rng.randint(len(opts)))]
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
    g={}
    for k in set(repair(a))|set(repair(b)):
        v=a.get(k,b.get(k)); g[k]=list(v) if isinstance(v,list) else v
    return repair(g)
def gvec(g):
    g=repair(g); v=[float(g[k]) for k in ("width","depth","learning_rate","weight_decay","batch_size","epochs","min_epochs","patience","inner_fraction","aux_weight","mixup_alpha","input_noise","ema_decay")]
    v+=[1.0 if g["mode"]=="auxiliary_quantiles" else 0.0, 1.0 if g["backbone"]=="mlp" else 0.0,
        1.0 if g["interaction_kind"]!="product" else 0.0, float(len(g["input_features"])), float(len(g["pair_names"]))]
    for s in FEATS: v.append(1.0 if s in g["input_features"] else 0.0)
    for s in FEATS: v.append(1.0 if any(s in p for p in g["pair_names"]) else 0.0)
    return np.array(v)
hist=[]
if LEDGER.exists():
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        try: hist.append(json.loads(line))
        except Exception: pass
seen={h["key"] for h in hist}
elites=[dict(h) for h in sorted([h for h in hist if float(h.get("reward",9.9))<9.0],key=lambda h:float(h["reward"]))[:8]]
print("resume: hist=%d elites=%d" % (len(hist),len(elites)),flush=True)
rng=np.random.RandomState(20261003); t_start=time.time()
def surrogate():
    if len(hist)<8: return None
    X=np.stack([gvec(h["genome"]) for h in hist]); r=np.array([float(h["reward"]) for h in hist])
    ok=np.isfinite(r)&(r<9.0)
    if ok.sum()<8: return None
    X=X[ok]; r=r[ok]; mu=X.mean(0); sd=X.std(0); sd[sd==0]=1
    A=np.hstack([(X-mu)/(sd+1e-9),np.ones((len(X),1))]); preds=[]
    for al in (0.3,1.0,3.0): preds.append(A@np.linalg.solve(A.T@A+al*np.eye(A.shape[1]),A.T@r))
    return {"mu":mu,"sd":sd,"preds":np.stack(preds)}
def util(sur,g,beta):
    if sur is None: return 0.0
    try:
        v=gvec(g); 
        if len(v)!=len(sur["mu"]): return 0.0
        v=np.concatenate([(v-sur["mu"])/(sur["sd"]+1e-9),[1.0]])
        p=sur["preds"]@v; return float(p.mean()-beta*p.std())
    except Exception: return 0.0
SEEDS=[repair({k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}),
       repair(dict(BASE,inner_fraction=0.3)),
       repair({**{k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()},"mode":"auxiliary_quantiles","width":24,"depth":3,"learning_rate":0.0003,"weight_decay":0.0186,"aux_weight":0.1517,"batch_size":256,"epochs":300,"patience":60,"min_epochs":60,"inner_fraction":0.256,"quantiles":[0.05,0.5,0.95]})]
N=int(sys.argv[1]) if len(sys.argv)>1 else 60; CAP=float(sys.argv[2]) if len(sys.argv)>2 else 2400.0
log=open(LEDGER,"a",encoding="utf-8"); op_stat={}
for t in range(N):
    if time.time()-t_start>CAP: print("TIME CAP",flush=True); break
    if t<len(SEEDS): g=SEEDS[t]; op="seed%d"%t
    else:
        sur=surrogate(); beta=float(np.clip(0.8-0.008*t,0.15,0.8)); cands=[]; cops=[]
        for _ in range(28):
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
    rw,per,dt,st=evaluate(g)
    rec={"t":t,"key":k,"op":op,"reward":rw,"per_fold":per,"seconds":dt,"status":st,"genome":g}
    hist.append(rec); log.write(json.dumps(rec,default=str)+"\n"); log.flush()
    o=op.split(":")[-1]; op_stat.setdefault(o,[0,0.0]); op_stat[o][0]+=1; op_stat[o][1]+=rw
    elites=[dict(h) for h in sorted([h for h in hist if h["reward"]<9.0],key=lambda h:float(h["reward"]))[:8]]
    print("[%3d] %-16s r=%+.4f %s (%.0fs) best=%+.4f" % (t,op,rw,",".join("d%d%+.3f"%(i2,p2) for i2,p2 in enumerate(per)),dt,float(elites[0]["reward"]) if elites else 9.9),flush=True)
json.dump({"elites":elites,"op_stat":op_stat},open(OUT/"elites31.json","w"),default=str,indent=1)
print("\nTOP:",flush=True)
for e in elites[:6]:
    gm=repair(e["genome"]); print("  %+.4f %s w=%d d=%d lr=%s wd=%s if=%.2f mix=%.1f noise=%.2f ema=%.2f aux=%.1f mode=%s back=%s kind=%s feats=%d pairs=%d"%(
      float(e["reward"]),e["key"],gm["width"],gm["depth"],gm["learning_rate"],gm["weight_decay"],gm["inner_fraction"],gm["mixup_alpha"],gm["input_noise"],gm["ema_decay"],gm["aux_weight"],gm["mode"],gm["backbone"],gm["interaction_kind"],len(gm["input_features"]),len(gm["pair_names"])))