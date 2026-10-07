"""Dream-RSI v7 - corrected surrogate + fixed crossover + STRICT isolation of the 689-row holdout.
Search trains ONLY on the 2065 rows that form the 3 dev folds (never the 689 holdout rows).
Self-test runs before searching and aborts if the critic is degenerate."""
import os, sys, json, time, hashlib, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"; OUT=Z/"research"/"dream_rsi_v7"; OUT.mkdir(parents=True,exist_ok=True)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); te=core.read_test(DATA)
x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float); xe=te[core.ALL_FEATURES].to_numpy(float)
FEATS=list(core.ALL_FEATURES); BASE=json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
COVER=np.zeros(len(x),bool)
for f in folds: COVER[folds[f]]=True
DEV=np.where(COVER)[0]; HOLD=np.where(~COVER)[0]
print("STRICT ISOLATION: search trains only on %d DEV rows; %d HOLD rows are never touched"%(len(DEV),len(HOLD)),flush=True)
def t_of(tag,seed,fold):
    for p in [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"), Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]:
        q=p/("%s__%s__%s.npz"%(tag,seed,fold))
        if q.exists():
            with np.load(q) as z: return z["time"]
    return None
P6={f:np.nanmean(np.stack([t_of("base",s,f) for s in (260927,260928,260931,260932,260933,260934)]),axis=0) for f in FL}
PMAE={f:float(np.abs(P6[f]-y[folds[f],1]).mean()) for f in FL}; PREF=float(np.mean(list(PMAE.values())))
print("parent MAE (fold mean) %.4f"%PREF,flush=True)
GRID={"width":[12,16,20,24,32],"depth":[1,2,3,4],"learning_rate":[0.0003,0.0005,0.001,0.002],
 "weight_decay":[0.0,0.003,0.01,0.0186,0.03],"batch_size":[64,128,256],"epochs":[200,300,500],
 "min_epochs":[40,60,80,120],"patience":[20,40,60,200],"inner_fraction":[0.1,0.2,0.26,0.35],
 "aux_weight":[0.0,0.1,0.2,0.3],"mode":["median_mae","auxiliary_quantiles"],
 "mixup_alpha":[0.0,0.1,0.2],"input_noise":[0.0,0.01,0.03],"ema_decay":[0.0,0.99,0.995],
 "backbone":["mlp","additive"],"interaction_kind":["product","product_augmented"]}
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
    g["input_features"]=f if len(f)>=2 else list(FEATS[:8]); f=g["input_features"]
    if g.get("backbone")=="mlp": g["interaction_kind"]="product"; g["pair_names"]=None  # validator requires None, not []
    else:
        g["backbone"]="additive"; P=[]; seen=set()
        for a,b in (g.get("pair_names") or []):
            if a in f and b in f and a!=b:
                kk=tuple(sorted((a,b)))
                if kk not in seen: seen.add(kk); P.append([a,b])
        g["pair_names"]=P
        if g.get("interaction_kind") not in ("product","bivariate","pair_attention","product_augmented"): g["interaction_kind"]="product_augmented"
        if g["interaction_kind"]!="product" and not P:
            rs=np.random.RandomState(len(f)); a,b=rs.choice(f,size=2,replace=False); g["pair_names"]=[[str(a),str(b)]]
    if g.get("mode") not in ("median_mae","auxiliary_quantiles"): g["mode"]="median_mae"
    if g["mode"]=="auxiliary_quantiles" and float(g.get("aux_weight",0))<=0: g["aux_weight"]=0.2
    g["inner_fraction"]=min(max(float(g.get("inner_fraction",0.2)),0.06),0.45)
    if float(g.get("min_epochs",60))>float(g.get("epochs",300)): g["min_epochs"]=max(20,int(float(g["epochs"])*0.25))
    for k in ("width","depth","epochs","min_epochs","patience","batch_size"): g[k]=int(g[k])
    for k in ("learning_rate","weight_decay","aux_weight","mixup_alpha","input_noise","ema_decay"): g[k]=float(g.get(k,0.0))
    g["target_scope"]="time"; g["family"]="distribution_neural"; return g
def gvec(g):
    g=repair(g)
    v=[float(g[k]) for k in ("width","depth","learning_rate","weight_decay","batch_size","epochs","min_epochs","patience","inner_fraction","aux_weight","mixup_alpha","input_noise","ema_decay")]
    v+=[1.0 if g["mode"]=="auxiliary_quantiles" else 0.0,1.0 if g["backbone"]=="mlp" else 0.0,1.0 if g["interaction_kind"]!="product" else 0.0,float(len(g["input_features"])),float(len(g["pair_names"] or []))]
    for s in FEATS: v.append(1.0 if s in g["input_features"] else 0.0)
    for s in FEATS: v.append(1.0 if any(s in p for p in (g["pair_names"] or [])) else 0.0)
    return np.array(v,dtype=float)
def gkey(g): return hashlib.sha1(json.dumps({k:(sorted(v) if isinstance(v,list) else v) for k,v in sorted(repair(g).items())},sort_keys=True,default=str).encode()).hexdigest()[:12]
def evaluate(g,seed=340001):
    cfg=repair(g); per=[]; t0=time.time()
    for f in FL:
        va=folds[f]; mask=COVER.copy(); mask[va]=False          # <-- trains only inside DEV, never HOLD
        pred,_=D.fit_predict(cfg,x[mask],y[mask],x[va],seed=seed,feature_names=FEATS)
        per.append(float(np.abs(np.asarray(pred[:,1],float)-y[va,1]).mean()))
    return float(np.mean(per)),per,float(time.time()-t0)
def rand_genome(rng):
    g={k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}
    for k,v in GRID.items(): g[k]=v[int(rng.randint(len(v)))]
    g["input_features"]=[str(s) for s in rng.choice(FEATS,size=int(rng.randint(6,15)),replace=False)]
    g["pair_names"]=[[str(a),str(b)] for a,b in [rng.choice(g["input_features"],size=2,replace=False) for _ in range(int(rng.randint(1,4)))]]
    return repair(g)
def mutate(g,rng,nm=None):
    g={k:(list(v) if isinstance(v,list) else v) for k,v in repair(g).items()}; nm=nm or int(rng.randint(1,4))
    for _ in range(nm):
        c=rng.random()
        if c<0.6:
            k=list(GRID.keys())[int(rng.randint(len(GRID)))]; opts=[o for o in GRID[k] if o!=g.get(k)] or list(GRID[k]); g[k]=opts[int(rng.randint(len(opts)))]
        elif c<0.85:
            f=list(g["input_features"]); free=[s for s in FEATS if s not in f]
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
    for k in set(a)|set(b):                       # FIXED: per-field coin flip
        va,vb=a.get(k),b.get(k)
        g[k]=(list(va) if isinstance(va,list) else va) if rng.random()<0.5 else (list(vb) if isinstance(vb,list) else vb)
    return repair(g)
class Critic:
    """ridge ensemble with EXPLICIT shapes: coef (3,k); predict(v)=v@coef.T -> (3,)"""
    def __init__(self,hist):
        ok=[h for h in hist if h.get("status")=="ok"]
        self.K=len(gvec(ok[0]["genome"])) if ok else 0
        self.ready=False
        if len(ok)<8: return
        X=np.stack([gvec(h["genome"]) for h in ok]); r=np.array([float(h["reward"]) for h in ok])
        assert X.shape[1]==self.K
        mu=X.mean(0); sd=X.std(0); sd[sd==0]=1; A=np.hstack([(X-mu)/(sd+1e-9),np.ones((len(X),1))])
        self.mu,self.sd,self.k=mu,sd,A.shape[1]
        self.coef=np.stack([np.linalg.solve(A.T@A+al*np.eye(self.k),A.T@r) for al in (0.3,1.0,3.0)])  # (3,k)
        self.ready=True
    def util(self,g,beta):
        v=gvec(g); assert len(v)==self.K and len(v)+1==self.k
        vv=np.concatenate([(v-self.mu)/(self.sd+1e-9),[1.0]])          # (k,)
        p=vv@self.coef.T                                               # (3,)
        assert p.shape==(3,)
        return float(p.mean()-beta*p.std()), p
# ---------- SELF-TEST: the critic must be non-degenerate ----------
rng=np.random.RandomState(11)
fake=[{"status":"ok","genome":rand_genome(rng),"reward":float(rng.normal(0,0.05))} for _ in range(12)]
C=Critic(fake); us=[]
for i in range(6):
    gg=rand_genome(rng); u,_=C.util(gg,0.5); us.append(u)
print("SELF-TEST critic: K=%d k=%d | utils=%s | spread=%.4f"%(
    C.K,C.k,["%+.4f"%u for u in us],float(np.std(us))),flush=True)
assert C.ready and np.std(us)>1e-6, "CRITIC DEGENERATE - abort"
# also verify crossover actually mixes
a=rand_genome(rng); b=rand_genome(rng); ch=crossover(a,b,np.random.RandomState(3))
diff=sum(1 for k in a if json.dumps(ch[k],default=str)!=json.dumps(a[k],default=str))
print("SELF-TEST crossover: fields differing from parent A = %d/%d"%(diff,len(a)),flush=True)
assert diff>0, "CROSSOVER IS A COPY OF PARENT A - abort"
print("SELF-TEST passed: critic informative, crossover mixes",flush=True)
# ---------- search ----------
N=int(sys.argv[1]) if len(sys.argv)>1 else 24; CAP=float(sys.argv[2]) if len(sys.argv)>2 else 1500.0
LED=OUT/"ledger.jsonl"; hist=[json.loads(l) for l in LED.read_text(encoding="utf-8").splitlines() if l.strip()] if LED.exists() else []
seen={h["key"] for h in hist}
elites=[dict(h) for h in sorted([h for h in hist if h.get("status")=="ok"],key=lambda h:float(h["reward"]))[:8]]
SEEDS=[repair({k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}),
       repair(dict(BASE,inner_fraction=0.3))]
log=open(LED,"a",encoding="utf-8"); t0=time.time()
for t in range(N):
    if time.time()-t0>CAP: print("TIME CAP",flush=True); break
    if t<len(SEEDS) and gkey(SEEDS[t]) not in seen: g=SEEDS[t]; op="seed%d"%t
    else:
        C=Critic(hist); beta=float(np.clip(0.8-0.01*len(hist),0.15,0.8)); cands=[]; cops=[]
        for _ in range(24):
            ch=np.random.RandomState(int(rng.randint(1<<30))); c=ch.random()
            if c<0.12 or not elites: g2=rand_genome(ch); o="random"
            elif c<0.78: g2=mutate(elites[int(ch.randint(len(elites)))]["genome"],ch); o="mutate"
            else: g2=crossover(elites[int(ch.randint(len(elites)))]["genome"],elites[int(ch.randint(len(elites)))]["genome"],ch); o="cross"
            cands.append(g2); cops.append(o)
        if C.ready:
            us=[C.util(g2,beta)[0] for g2 in cands]; i=int(np.argmax(us)); g=cands[i]; op="dream:"+cops[i]
        else:
            g=cands[0]; op="rand:"+cops[0]
    k=gkey(g)
    if k in seen:
        g=mutate(g,rng,2); k=gkey(g)
        if k in seen: continue
    seen.add(k)
    mae,per,dt=evaluate(g); rw=mae-PREF
    rec={"t":t,"key":k,"op":op,"reward":rw,"mae":mae,"per_fold":per,"seconds":dt,"status":"ok","genome":g}
    hist.append(rec); log.write(json.dumps(rec,default=str)+"\n"); log.flush()
    elites=[dict(h) for h in sorted([h for h in hist if h.get("status")=="ok"],key=lambda h:float(h["reward"]))[:8]]
    print("[%3d] %-14s r=%+.4f mae=%.4f (%.0fs) best=%+.4f"%(t,op,rw,mae,dt,float(elites[0]["reward"])),flush=True)
json.dump({"elites":elites,"parent":PREF,"holdout_isolated":True},open(OUT/"elites.json","w"),default=str,indent=1)
print("DONE",flush=True)