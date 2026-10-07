"""Local-only matched T2 foundation score after cold fit and fresh saved audit."""
import json,hashlib,datetime
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
GPU=ROOT.parent;phase=GPU/'conditional_energy_v2'
run=ROOT/'cold_t2_windows_run_v1';audit=ROOT/'cold_t2_windows_saved_audit_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert (run/'COMPLETED.json').exists() and not (run/'FAILED.json').exists()
state=json.loads((phase/'STATE.json').read_text());rows=[]
for fold in range(3):
 receipt=json.loads((audit/f'fold{fold}'/'AUDIT_COMPLETED.json').read_text())
 completed=json.loads((run/f'fold{fold}'/'COMPLETED.json').read_text())
 assert receipt['passed'] and receipt['fresh_process_saved_prediction_exact']
 assert completed['actual_adamw_updates']==11280
 path=run/f'fold{fold}'/'private_capsule'/'trained'/f'fold{fold}'/'QUERY_T2_PREDICTIONS.npz'
 assert sha(path)==receipt['prediction_sha256']
 with np.load(path,allow_pickle=False) as p,np.load(GPU/'metric_only'/f'repeat_f{fold}_inner.npz',allow_pickle=False) as q:
  assert np.array_equal(p['query_ids'],q['query_ids'])
  prediction=p['T2'];truth=q['query_y']
  assert prediction.shape==truth.shape==(368,2) and np.isfinite(prediction).all() and (prediction>0).all()
  w=np.abs(prediction-truth).sum(0)/np.abs(truth).sum(0)
  score=float(100-50*w.sum())
 arms=[]
 for chain,item in state['chains'].items():
  if item['scope']!=f'repeat_f{fold}_inner' or not item['points']:continue
  best=max(item['points'],key=lambda v:v['score'])
  arms.append(dict(arm=item['arm'],descriptive_best_completed_step=best['step'],
   own_inner_local_score=best['score'],minus_sameFIT_cold_T2=best['score']-score,
   complete_current_training=item['status']=='administrative_cap'))
 rows.append(dict(fold=fold,scope=f'repeat_f{fold}_inner',FIT_rows=1468,query_rows=368,
  T2_local_score=score,T2_WMAPE_iron=float(w[0]),T2_WMAPE_time=float(w[1]),
  saved_prediction_sha256=sha(path),fresh_process_audit_sha256=sha(audit/f'fold{fold}'/'AUDIT_COMPLETED.json'),
  source_fit_scope_and_recipe_bound=True,new_arms_at_available_points=arms))
report=dict(reviewed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 sameFIT_cold_T2_parent_foundation_complete=True,actual_source_neural_updates=33840,
 all_three_fresh_process_saved_decoders_exact=True,rows=rows,
 LOCAL_ONLY=True,development_inner_reused=True,official_score_claimed=False,
 W07_or_C063_strong_control_rebuilt=False,selected_epoch_or_feedback_policy_changed=False,
 old_weight_scope_failure_not_bypassed=True,cold_control_independent_training_noise_calibrated=False)
path=ROOT/'ROOT_COLD_T2_FOUNDATION_REVIEW.json'
assert not path.exists(),'Existing root baseline review must be preserved'
path.write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode())
print(json.dumps(dict(rows=rows,local_only=True,W07_C063_strong_control=False),ensure_ascii=False))
