import json, hashlib
from pathlib import Path
import numpy as np
BASE=Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005")
dset=np.load(Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz"),allow_pickle=False)
y=np.asarray(dset['y'],float)
parent_base=BASE/r"pair_graph_20_causal_v1\run_20261005_030144\parent_capsules"
pred_base=BASE/r"strict_program_dream_v16\runs_fixed"
def wmape(p,t): return np.abs(np.asarray(p,float)-np.asarray(t,float)).sum(0)/np.maximum(np.abs(np.asarray(t,float)).sum(0),1e-12)
out={"schema":"strict_program_dream_v16_local_outer_score","status":"LOCAL_ONLY_OUTER_SCORE","folds":[]}
for d in range(3):
 cap=np.load(parent_base/f"dev{d}.npz",allow_pickle=False); idx=np.asarray(cap['vi'],int); p=np.load(pred_base/f"local_dev{d}"/"query_prediction.npy",allow_pickle=False); base=np.asarray(cap['pv'],float); truth=y[idx]; par=wmape(base,truth); cand=wmape(p,truth); gain=par-cand
 out["folds"].append({"dev":d,"query_rows":int(len(idx)),"parent_wmape":par.tolist(),"candidate_wmape":cand.tolist(),"gain":gain.tolist(),"both_positive":bool(np.all(gain>0)),"pred_sha256":hashlib.sha256(np.asarray(p,dtype=np.float32).tobytes()).hexdigest()})
out["all_three_dual_positive"]=bool(all(x["both_positive"] for x in out["folds"])); out["candidate_zip_created"]=False; out["official_score"]=None; out["outer_labels_used"]="local_scorer_only"; out["remote_outer_labels_absent"]=True
(BASE/r"strict_program_dream_v16\V16_FIXED_LOCAL_OUTER_SCORE.json").write_text(json.dumps(out,indent=2),encoding="utf-8"); print(json.dumps(out,indent=2))

