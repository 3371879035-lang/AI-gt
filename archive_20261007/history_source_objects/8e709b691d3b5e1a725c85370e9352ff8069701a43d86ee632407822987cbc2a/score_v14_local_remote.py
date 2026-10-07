import json, hashlib
from pathlib import Path
import numpy as np
BASE=Path(r"D:\AI+钢铁4\research")
y=np.asarray(np.load(BASE/r"dual_oof5_v1\remote_package\dataset.npz")['y'],float)
parent_base=BASE/r"overnight_cpu_20261005\pair_graph_20_causal_v1\run_20261005_030144\parent_capsules"
pred_base=BASE/r"overnight_cpu_20261005\strict_program_dream_v14\runs_remote_final2\runs"
def wmape(p,t):
 p=np.asarray(p,float); t=np.asarray(t,float); return np.abs(p-t).sum(0)/np.maximum(np.abs(t).sum(0),1e-12)
out={"schema":"strict_program_dream_v14_local_outer_score","status":"LOCAL_ONLY_OUTER_SCORE","folds":[]}
for d in range(3):
 cap=np.load(parent_base/f"dev{d}.npz"); idx=np.asarray(cap['vi'],int); p=np.load(pred_base/f"dev{d}"/"query_prediction.npy"); base=np.asarray(cap['pv'],float); truth=y[idx]; par=wmape(base,truth); cand=wmape(p,truth); gain=par-cand
 out['folds'].append({"dev":d,"query_rows":int(len(idx)),"parent_wmape":par.tolist(),"remote_candidate_wmape":cand.tolist(),"remote_gain":gain.tolist(),"remote_both_positive":bool(np.all(gain>0)),"remote_pred_sha256":hashlib.sha256(np.asarray(p,dtype=np.float32).tobytes()).hexdigest()})
out['remote_all_three_dual_positive']=bool(all(x['remote_both_positive'] for x in out['folds'])); out['candidate_zip_created']=False; out['official_score']=None; out['outer_labels_used']='local_scorer_only'; out['remote_outer_labels_absent']=True
path=BASE/r"overnight_cpu_20261005\strict_program_dream_v14\V14_LOCAL_OUTER_SCORE.json"; path.write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps(out,indent=2))
