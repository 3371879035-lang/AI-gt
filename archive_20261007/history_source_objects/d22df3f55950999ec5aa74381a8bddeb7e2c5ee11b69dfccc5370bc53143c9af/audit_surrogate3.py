import json, numpy as np
from pathlib import Path
Z=Path("Z:/")
hdr=open(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_features.csv",encoding="utf-8").readline().strip().split(",")
FEATS=hdr[1:]
def gvec(g):
    v=[float(g.get(k,0.0) or 0.0) for k in ("width","depth","learning_rate","weight_decay","batch_size","epochs","min_epochs","patience","inner_fraction","aux_weight","mixup_alpha","input_noise","ema_decay")]
    v+=[1.0 if g.get("mode")=="auxiliary_quantiles" else 0.0, 1.0 if g.get("backbone")=="mlp" else 0.0, 1.0 if g.get("interaction_kind")!="product" else 0.0, float(len(g.get("input_features",[]))), float(len(g.get("pair_names",[])))]
    for s in FEATS: v.append(1.0 if s in g.get("input_features",[]) else 0.0)
    for s in FEATS: v.append(1.0 if any(s in p for p in g.get("pair_names",[])) else 0.0)
    return np.array(v)
p=Z/"research"/"dream_rsi_v4"/"ledger.jsonl"
recs=[json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
ok=[r for r in recs if r.get("status")=="ok"]
X=np.stack([gvec(r["genome"]) for r in ok]); rr=np.array([float(r["reward"]) for r in ok])
mu=X.mean(0); sd=X.std(0); sd[sd==0]=1
A=np.hstack([(X-mu)/(sd+1e-9),np.ones((len(X),1))])
print("X",X.shape,"A",A.shape,"mu",mu.shape)
try:
    w=np.linalg.solve(A.T@A+1.0*np.eye(A.shape[1]),A.T@rr); print("solve ok",w.shape)
except Exception as e: print("solve EXC:",type(e).__name__,e)
v=gvec(ok[0]["genome"]); print("v",v.shape,"len(mu)",len(mu))
try:
    vv=np.concatenate([(v-mu)/(sd+1e-9),[1.0]]); print("vv",vv.shape)
    print("P@vv", (A@w)@vv)
except Exception as e: print("EXC:",type(e).__name__,e)