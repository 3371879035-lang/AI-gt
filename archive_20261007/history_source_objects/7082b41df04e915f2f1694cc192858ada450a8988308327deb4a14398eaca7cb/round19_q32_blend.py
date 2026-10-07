"""Round19: pre-registered q32 parent-anchor residual blends.
No fitting is performed; q32 fresh predictions are loaded from fold-local
training caches and shrunk toward frozen T2 base6 parent. Local exact Time
WMAPE only; no test labels, official score, ZIP or RL.
"""
from pathlib import Path
import json, numpy as np, hashlib
SRC=Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT=Path(r"D:\AI+钢铁\research\overnight_20260929")
POOL=ROOT/"pool"
head=SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns={"__name__":"round19_q32_blend"}
exec(compile(head,str(SRC),"exec"),ns)
FOLDS=("dev0","dev1","dev2")
BASE_MEMBERS=[("base",s) for s in (260927,260928,260931,260932,260933,260934)]
QMEMBERS=[("q32",260945),("q32",260946)]
ALPHAS=(0.25,0.5)
OUT=ROOT/"round19_q32_blend.json"
LOG=ROOT/"round19_stdout.log"
def say(x):
 print(x,flush=True)
 with LOG.open("a",encoding="utf-8") as f:f.write(str(x)+"\n")
def qpred(seed,fold):
 p=POOL/f"q32__{seed}__{fold}.npz"
 with np.load(p,allow_pickle=False) as z:
  a=np.asarray(z["time"],dtype=float)
  e=int(np.asarray(z["epochs"]).item())
 if not np.isfinite(a).all() or (a<=0).any(): raise ValueError(f"invalid q32 {p}")
 return a,e
rows=[]
for fold in FOLDS:
 y=np.asarray(ns["Y"][ns["FOLDS"][fold][1]][:,1],dtype=float)
 mdv2=np.asarray(ns["MDV2"][fold],dtype=float)
 bp=[np.asarray(ns["cached_time"]("base",s,fold),dtype=float) for _,s in BASE_MEMBERS]
 q=[qpred(s,fold)[0] for _,s in QMEMBERS]
 parent=.5*mdv2+.5*np.mean(bp,axis=0)
 qcandidate=.5*mdv2+.5*np.mean(bp+q,axis=0)
 ep=np.abs(y-parent); basewm=float(ep.sum()/np.abs(y).sum())
 for alpha in ALPHAS:
  cand=parent+alpha*(qcandidate-parent)
  ec=np.abs(y-cand)
  d=float(50*(ep.sum()-ec.sum())/np.abs(y).sum())
  rows.append({"fold":fold,"alpha":alpha,"candidate":f"base6_q32_blend_a{alpha:.2f}","parent_time_wmape":basewm,"candidate_time_wmape":float(ec.sum()/np.abs(y).sum()),"score_delta_vs_base6":d,"mae_delta_vs_base6":float(ec.mean()-ep.mean()),"finite":bool(np.isfinite(cand).all()),"positive":bool((cand>0).all()),"count":int(len(y)),"q32_epochs": [qpred(s,fold)[1] for _,s in QMEMBERS]})
 for j,seed in enumerate([260945,260946]):
  pass
summary=[]
for alpha in ALPHAS:
 rr=[r for r in rows if r["alpha"]==alpha]; ds=[r["score_delta_vs_base6"] for r in rr]; summary.append({"alpha":alpha,"fold_deltas":ds,"mean":float(np.mean(ds)),"worst_fold":float(np.min(ds)),"all_fold_positive":bool(all(x>0 for x in ds)),"valid":bool(all(r["finite"] and r["positive"] for r in rr))})
for r in rows:say(f"ROUND19 {r['fold']} {r['candidate']} score_delta={r['score_delta_vs_base6']:+.9f} mae_delta={r['mae_delta_vs_base6']:+.9f}")
for s in summary:say(f"ROUND19 SUMMARY alpha={s['alpha']} deltas={s['fold_deltas']} mean={s['mean']:+.9f} worst={s['worst_fold']:+.9f} all_fold_positive={s['all_fold_positive']}")
res={"round":19,"proposal":str(ROOT/"ROUND19_PROPOSAL.json"),"comparison_boundary":"LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; never official score.","rows":rows,"summaries":summary,"no_training":True,"no_test_labels":True,"no_official_score":True,"no_rl":True,"no_zip":True}
OUT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
say("ROUND19 done; no candidate ZIP created")
