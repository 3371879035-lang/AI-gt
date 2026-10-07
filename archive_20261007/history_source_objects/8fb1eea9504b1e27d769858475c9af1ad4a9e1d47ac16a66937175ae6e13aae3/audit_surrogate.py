import json, numpy as np, sys, importlib.util
from pathlib import Path
Z=Path("Z:/")
D=importlib.util.spec_from_file_location("distc", Z/"driver"/"distribution_x.py")
import importlib; D=importlib.util.module_from_spec(D); D.loader.exec_module(D)
FEATS=None
import csv
rows=list(csv.DictReader(open(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_features.csv",encoding="utf-8"))[0] if False else [])
FEATS=[l.split(",")[1] for l in open(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_features.csv",encoding="utf-8").read().splitlines()[0:1][0].split(",")[1:] if l] if False else None
import io
hdr=open(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_features.csv",encoding="utf-8").readline().strip().split(",")
FEATS=hdr[1:]
def gvec(g):
    v=[float(g.get(k,0.0) or 0.0) for k in ("width","depth","learning_rate","weight_decay","batch_size","epochs","min_epochs","patience","inner_fraction","aux_weight","mixup_alpha","input_noise","ema_decay")]
    v+=[1.0 if g.get("mode")=="auxiliary_quantiles" else 0.0, 1.0 if g.get("backbone")=="mlp" else 0.0, 1.0 if g.get("interaction_kind")!="product" else 0.0, float(len(g.get("input_features",[]))), float(len(g.get("pair_names",[])))]
    for s in FEATS: v.append(1.0 if s in g.get("input_features",[]) else 0.0)
    for s in FEATS: v.append(1.0 if any(s in p for p in g.get("pair_names",[])) else 0.0)
    return np.array(v)
for tag,f in (("v3","ledger31.jsonl"),("v4","ledger.jsonl")):
    p=Z/"research"/("dream_rsi_v3" if tag=="v3" else "dream_rsi_v4")/f
    recs=[json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    L=[len(gvec(r["genome"])) for r in recs if r.get("genome")]
    keysets={tuple(sorted(r["genome"].keys())) for r in recs if r.get("genome")}
    print("%s records=%d | gvec lengths: %s | distinct key-sets: %d"%(tag,len(recs),sorted(set(L)),len(keysets)))
    ok=[r for r in recs if r.get("status")=="ok"] if tag=="v4" else [r for r in recs if float(r.get("reward",9.9))<9.0]
    print("   usable records=%d"%len(ok))
    # simulate the surrogate as the engine would, and test every record's util() call for exceptions
    if len(ok)>=8:
        X=np.stack([gvec(r["genome"]) for r in ok]); rr=np.array([float(r["reward"]) for r in ok])
        mu=X.mean(0); sd=X.std(0); sd[sd==0]=1
        A=np.hstack([(X-mu)/(sd+1e-9),np.ones((len(X),1))]); pr=[]
        for al in (0.3,1.0,3.0): pr.append(A@np.linalg.solve(A.T@A+al*np.eye(A.shape[1]),A.T@rr))
        P=np.stack(pr)
        bad=0
        for r in ok:
            v=gvec(r["genome"])
            if len(v)!=len(mu): bad+=1; continue
            try:
                vv=np.concatenate([(v-mu)/(sd+1e-9),[1.0]]); P@vv
            except Exception: bad+=1
        print("   util() calls that would raise / mismatch: %d of %d"%(bad,len(ok)))