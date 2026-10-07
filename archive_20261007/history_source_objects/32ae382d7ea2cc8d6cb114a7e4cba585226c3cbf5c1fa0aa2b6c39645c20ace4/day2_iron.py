"""Iron-specific search: can ANY config in our genome space beat the incumbent iron column?
Reward = fold-mean MAE(iron) - champion-reference MAE. Train on fold-train rows (1376) as the
reference did; strict DEV-only training; 20 random/mutated configs."""
import os,sys,json,time,importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"; OUT=Z/"research"/"day2_iron"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FE=list(core.ALL_FEATURES); BASE=json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
# champion-reference iron predictions per fold (local champion lineage)
CH={}
for f in FL:
    if f=="dev2":
        p=Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
        CH[f]=np.load(p)["pred"][:,0]
    else:
        CH[f]=np.load(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))["baseline"][:,0]
CM={f:float(np.abs(CH[f]-y[folds[f],0]).mean()) for f in FL}
print("champion iron ref MAE:",{k:round(v,3) for k,v in CM.items()},"mean %.4f"%np.mean(list(CM.values())),flush=True)
GRID={"width":[12,16,20,24,32],"depth":[1,2,3,4],"learning_rate":[0.0005,0.001,0.002],"weight_decay":[0.0,0.003,0.01,0.03],
 "batch_size":[128,256],"epochs":[200,300],"min_epochs":[40,80],"patience":[40,60],"inner_fraction":[0.2,0.3],
 "aux_weight":[0.0,0.2,0.3],"mode":["median_mae","auxiliary_quantiles"],"mixup_alpha":[0.0,0.1],"input_noise":[0.0,0.01],
 "ema_decay":[0.0,0.99],"backbone":["additive","mlp"],"interaction_kind":["product","product_augmented"]}
def rep(g):
    g=dict(g)
    f=[s for s in dict.fromkeys(g.get("input_features") or []) if s in FE] or list(FE[:8]); g["input_features"]=f
    if g.get("backbone")=="mlp": g["interaction_kind"]="product"; g["pair_names"]=None
    else:
        g["backbone"]="additive"; P=[]; seen=set()
        for a,b in (g.get("pair_names") or []):
            if a in f and b in f and a!=b and tuple(sorted((a,b))) not in seen: seen.add(tuple(sorted((a,b)))); P.append([a,b])
        g["pair_names"]=P
        if g.get("interaction_kind")!="product" and not P: g["interaction_kind"]="product"
    g.setdefault("quantiles",[0.1,0.5,0.9]); g.setdefault("eval_every",5)
    for k in ("width","depth","epochs","min_epochs","patience","batch_size","eval_every"): g[k]=int(g.get(k,{"width":16,"depth":2,"epochs":300,"min_epochs":60,"patience":40,"batch_size":256,"eval_every":5}[k]))
    for k in ("learning_rate","weight_decay","aux_weight","inner_fraction","mixup_alpha","input_noise","ema_decay"): g[k]=float(g.get(k,0.0))
    if g["inner_fraction"]<=0 or g["inner_fraction"]>=0.5: g["inner_fraction"]=0.2
    if g["min_epochs"]>g["epochs"]: g["min_epochs"]=max(20,g["epochs"]//4)
    if g["mode"]=="auxiliary_quantiles" and g["aux_weight"]<=0: g["aux_weight"]=0.2
    g["target_scope"]="iron"; g["family"]="distribution_neural"; return g
rng=np.random.RandomState(4242); res=[]
t0=time.time()
g0=rep({k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}); g0["inner_fraction"]=0.3
cands=[g0]
for i in range(19):
    g={k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}
    for k,v in GRID.items(): g[k]=v[int(rng.randint(len(v)))]
    g["input_features"]=[str(s) for s in rng.choice(FE,size=int(rng.randint(6,15)),replace=False)]
    pr=[[str(a),str(b)] for a,b in [rng.choice(g["input_features"],size=2,replace=False) for _ in range(int(rng.randint(1,4)))]]
    g["pair_names"]=pr; cands.append(rep(g))
for i,g in enumerate(cands):
    try:
        per=[]
        for f in FL:
            va=folds[f]; mask=np.ones(len(x),bool); mask[va]=False
            p,_=D.fit_predict(g,x[mask],y[mask],x[va],seed=340001,feature_names=FE)
            per.append(float(np.abs(np.asarray(p[:,0],float)-y[va,0]).mean()))
        rw=float(np.mean(per))-float(np.mean(list(CM.values())))
        res.append({"i":i,"mae":float(np.mean(per)),"per_fold":[round(v,3) for v in per],"reward":rw,"genome":g})
        print("[%2d] mae %.3f (%+.3f vs champ %.3f) %s"%(i,np.mean(per),rw,np.mean(list(CM.values())),[round(v,2) for v in per]),flush=True)
    except Exception as e:
        print("[%2d] FAIL %s"%(i,str(e)[:70]),flush=True)
json.dump(res,open(OUT/"iron_search.json","w"),default=str,indent=1)
ok=[r for r in res if r.get("reward") is not None]
if ok:
    b=min(ok,key=lambda r:r["reward"]); print("\nBEST iron: %.3f (%+.3f vs champion) key-config=%s"%(b["mae"],b["reward"],{k:b["genome"][k] for k in ("width","depth","learning_rate","mode","backbone","inner_fraction")}),flush=True)
print("DONE",flush=True)