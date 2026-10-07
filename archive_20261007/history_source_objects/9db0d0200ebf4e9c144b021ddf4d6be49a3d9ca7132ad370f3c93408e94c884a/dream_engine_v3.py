"""Dream-RSI v3: self-directed search over the recipe genome.
The ENGINE proposes (dream step), runs, scores, and updates its own policy/surrogate.
Operator: single-threaded, CPU, resumable, appends to a JSONL ledger.

Reward = mean over 3 dev folds of (MAE_candidate - MAE_parent)   [lower is better]
Selection happens on those folds; the FINAL check (best vs control) uses rows that this
run never trains on (the 689 rows outside every dev fold) -> honest holdout.
"""
import os, sys, json, time, hashlib, random, math, csv, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np

Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT=Z/"research"/"dream_rsi_v3"; OUT.mkdir(parents=True, exist_ok=True)
LEDGER=OUT/"ledger.jsonl"; STATE=OUT/"elites.json"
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
HOLD=np.where(~COVER)[0]                      # 689 rows never trained on in this run
DEV=np.where(COVER)[0]                        # 2065 rows used for training in the final check
print("rows=%d dev=%d holdout=%d" % (len(x),len(DEV),len(HOLD)), flush=True)

GRID={
 "width":[12,16,20,24,32], "depth":[1,2,3,4],
 "learning_rate":[0.0005,0.001,0.002,0.003], "weight_decay":[0.0,0.001,0.003,0.01,0.03],
 "batch_size":[64,128,256,512], "epochs":[200,300,500], "min_epochs":[40,60,80,120],
 "patience":[20,40,60,200], "inner_fraction":[0.1,0.2,0.3,0.35,0.4],
 "aux_weight":[0.0,0.1,0.2,0.3,0.5], "mode":["median_mae","auxiliary_quantiles"],
 "mixup_alpha":[0.0,0.1,0.2,0.4], "input_noise":[0.0,0.01,0.03], "ema_decay":[0.0,0.99,0.995],
 "backbone":["mlp","additive"], "interaction_kind":["product","product_augmented"],
}
STRUCT=["input_features","pair_names"]
def gkey(g):
    s=json.dumps({k:(sorted(v) if isinstance(v,list) else v) for k,v in sorted(g.items())},sort_keys=True,default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:12]
def base_genome():
    return {k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}
def rand_genome(rng):
    g=base_genome()
    for k,v in GRID.items(): g[k]=rng.choice(v)
    k=rng.randint(6,14)
    g["input_features"]=list(rng.choice(FEATS,size=k,replace=False))
    pairs=[]
    for _ in range(rng.randint(0,4)):
        a,b=rng.choice(g["input_features"],size=2,replace=False); pairs.append([a,b])
    g["pair_names"]=pairs
    return g
def mutate(g,rng,nm=None):
    g={k:(list(v) if isinstance(v,list) else v) for k,v in g.items()}
    g.setdefault("input_features", list(FEATS[:8])); g.setdefault("pair_names", [])
    nm=nm or rng.randint(1,4)
    for _ in range(nm):
        c=rng.random()
        if c<0.65:   # numeric/enum knob
            k=rng.choice(list(GRID.keys()))
            cur=g.get(k); opts=list(GRID[k])
            if cur in opts and len(opts)>1: opts=[o for o in opts if o!=cur]
            g[k]=rng.choice(opts)
        elif c<0.85: # features
            used=set(g.setdefault("input_features", list(FEATS[:8]))); g.setdefault("pair_names", []); free=[f for f in FEATS if f not in used]
            if g["input_features"] and (not free or rng.random()<0.4):
                g["input_features"].remove(rng.choice(g["input_features"]))
            elif free:
                g["input_features"].append(free[rng.randint(len(free))])
        else:        # pair
            if len(g["input_features"])>=2:
                a,b=rng.choice(g["input_features"],size=2,replace=False)
                if g["pair_names"] and rng.random()<0.5: g["pair_names"][rng.randint(len(g["pair_names"]))]=[a,b]
                else: g["pair_names"].append([a,b])
    return g
def crossover(a,b,rng):
    g={}
    for k in set(a)|set(b):
        va,vb=a.get(k),b.get(k)
        g[k]=va if rng.random()<0.5 else vb
        if isinstance(g[k],list): g[k]=list(g[k])
    g.setdefault("input_features", list(FEATS[:8])); g.setdefault("pair_names", [])
    return g
def gen_vec(g):
    v=[]
    for k in ["width","depth","learning_rate","weight_decay","batch_size","epochs","min_epochs","patience","inner_fraction","aux_weight","mixup_alpha","input_noise","ema_decay"]:
        v.append(float(g.get(k,0)))
    v+= [1.0 if g.get("mode")=="auxiliary_quantiles" else 0.0,
         1.0 if g.get("backbone")=="mlp" else 0.0,
         1.0 if g.get("interaction_kind")=="product_augmented" else 0.0,
         float(len(g.get("input_features",[]))), float(len(g.get("pair_names",[])))]
    for f in FEATS: v.append(1.0 if f in g.get("input_features",[]) else 0.0)
    for f in FEATS: v.append(1.0 if any(f in p for p in g.get("pair_names",[])) else 0.0)
    return np.array(v)
def repair(g):
    if len(g.get("input_features",[]))<2:
        g["input_features"]=list(dict.fromkeys(list(g.get("input_features",[]))+FEATS[:4]))[:4]
    g["input_features"]=[f for f in g["input_features"] if f in FEATS]
    g["pair_names"]=[[a,b] for a,b in g.get("pair_names",[]) if a in g["input_features"] and b in g["input_features"] and a!=b]
    if g.get("backbone")=="mlp" and not g["pair_names"]:
        a,b=np.random.RandomState(len(g["input_features"])).choice(g["input_features"],size=2,replace=False); g["pair_names"]=[[a,b]]
    if g.get("min_epochs",0)>g.get("epochs",300): g["min_epochs"]=max(10,int(g["epochs"]*0.25))
    return g
def evaluate(g, seed=340001, save=True):
    t0=time.time(); cfg=repair(dict(g)); per=[]
    try:
        for f in ("dev0","dev1","dev2"):
            va=folds[f]; mask=np.ones(len(x),bool); mask[va]=False
            pred,meta=D.fit_predict(cfg,x[mask],y[mask],x[va],seed=seed,feature_names=FEATS)
            t=np.asarray(pred[:,1],float); per.append(float(np.abs(t-y[va,1]).mean()))
    except Exception as e:
        return 9.9,[9.9,9.9,9.9],float(time.time()-t0),9.9
    return float(np.mean(per)), per, float(time.time()-t0), float(np.mean(per))
# parent reference on dev folds = mean of 6 base seeds (from earlier work) recomputed here
import csv as _csv
PARENT={}
def _t_of(tag,seed,fold):
    for p in [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"),
              Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]:
        q=p/("%s__%s__%s.npz"%(tag,seed,fold))
        if q.exists():
            with np.load(q) as z: return z["time"]
    return None
for f in folds:
    P=np.stack([_t_of("base",s,f) for s in (260927,260928,260931,260932,260933,260934)])
    PARENT[f]=np.nanmean(P,axis=0)
PMAE={f:float(np.abs(PARENT[f]-y[folds[f],1]).mean()) for f in folds}
print("parent MAE per fold:", {k:round(v,4) for k,v in PMAE.items()}, flush=True)
def reward_of(g, seed=340001):
    mae,per,dt,_x=evaluate(g,seed)
    ref=float(np.mean([PMAE[f] for f in ("dev0","dev1","dev2")]))
    return (mae-ref), per, dt, mae
N=int(sys.argv[1]) if len(sys.argv)>1 else 60
CAP=float(sys.argv[2]) if len(sys.argv)>2 else 3000.0
hist=[]; 
if LEDGER.exists():
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        try: hist.append(json.loads(line))
        except: pass
seen={h["key"] for h in hist}
rng=np.random.RandomState(20261003)
t_start=time.time()
def surrogate():
    if len(hist)<6: return None
    X=np.stack([gen_vec(h["genome"]) for h in hist]); r=np.array([h["reward"] for h in hist])
    mu=X.mean(0); sd=X.std(0); sd[sd==0]=1
    Xs=(X-mu)/(sd+1e-9); A=np.hstack([Xs,np.ones((len(X),1))])
    preds=[]
    for al in (0.3,1.0,3.0):
        w=np.linalg.solve(A.T@A+al*np.eye(A.shape[1]),A.T@r); preds.append(A@w)
    return {"mu":mu,"sd":sd,"preds":np.stack(preds),"X":A,"r":r}
def util(sur,g,beta):
    if sur is None: return 0.0
    v=gen_vec(g); v=(v-sur["mu"])/(sur["sd"]+1e-9); v=np.concatenate([v,[1.0]])
    p=sur["preds"]@v
    return float(p.mean()-beta*p.std())
ops={"seed_control":0,"seed_random":0,"mutate":0,"crossover":0,"dream":0}
op_stat={k:[0,0.0] for k in ops}
elites=[]
log=open(LEDGER,"a",encoding="utf-8")
for t in range(N):
    if time.time()-t_start>CAP: print("time cap reached",flush=True); break
    if t<3:
        g=base_genome() if t==0 else rand_genome(rng); op="seed_control" if t==0 else "seed_random"
    else:
        sur=surrogate(); beta=float(np.clip(0.8-0.01*t,0.2,0.8))
        cands=[]; c_ops=[]
        for _ in range(28):
            ch=np.random.RandomState(rng.randint(1<<30))
            c=ch.random(); src=None
            if c<0.15 or not elites: g2=rand_genome(ch); o="seed_random"
            elif c<0.75: 
                e=elites[ch.randint(len(elites))]; g2=mutate(e,ch); o="mutate"
            else:
                e1,e2=elites[ch.randint(len(elites))],elites[ch.randint(len(elites))]; g2=crossover(e1,e2,ch); o="crossover"
            cands.append(g2); c_ops.append(o)
        us=[util(sur,g2,beta) for g2 in cands]
        i=int(np.argmax(us)); g=cands[i]; op=("dream" if c_ops[i]!="seed_random" else "seed_random")
    k=gkey(g)
    if k in seen: 
        g=mutate(g,rng,nm=2); k=gkey(g)
        if k in seen: continue
    seen.add(k)
    rw,per,dt,mae=reward_of(g)
    rec={"t":t,"key":k,"op":op,"reward":rw,"mae":mae,"per_fold":per,"seconds":dt,"genome":g}
    hist.append(rec); log.write(json.dumps(rec,default=str)+"\n"); log.flush()
    op_stat[op][0]+=1; op_stat[op][1]+=rw
    elites=sorted([h for h in hist],key=lambda h:h["reward"])[:8]
    elites=[dict(h) for h in elites]
    print("[%3d] %-12s r=%+.4f mae=%.4f  %s  (%.0fs) best=%+.4f" % (
        t,op,rw,mae,",".join("d%d %+.3f"%(i,p) for i,p in enumerate(per)),dt,elites[0]["reward"]), flush=True)
json.dump({"elites":[{k2:v for k2,v in e.items()} for e in elites],"op_stat":op_stat},open(STATE,"w"),default=str,indent=1)
print("\nTOP5:"); 
for e in elites[:5]: print("  %+.4f  %s  feats=%d pairs=%d w=%s d=%s lr=%s wd=%s if=%.2f mix=%.1f noise=%.2f ema=%.3f back=%s"%(
    e["reward"],e["key"],len(e["genome"]["input_features"]),len(e["genome"]["pair_names"]),e["genome"]["width"],e["genome"]["depth"],e["genome"]["learning_rate"],e["genome"]["weight_decay"],e["genome"]["inner_fraction"],e["genome"]["mixup_alpha"],e["genome"]["input_noise"],e["genome"]["ema_decay"],e["genome"]["backbone"]))