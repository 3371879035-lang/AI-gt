"""Verify completed crossfit routing and its separately learned global control."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
import numpy as np
from sklearn.model_selection import KFold
from controller import save
from review_expert_complete import read
from crossfit_disagreement_routing import RoutingModel,digest_array
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 if (ROOT/'REVIEW_44.json').exists():raise FileExistsError('Immutable review already exists')
 observed=[];jobs=[]
 with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as ds:X=ds['X'].copy()
 for fold in ['dev0','dev1']:
  v,c,a,row=read('E396_CrossfitConditionalDisagreement',fold)
  if sha(v['model_path'])!=v['model_sha256']:raise ValueError('Model changed')
  wm=np.abs(a['pred']-a['truth']).sum(0)/np.abs(a['truth']).sum(0)
  np.testing.assert_allclose(wm,[v['metrics']['wmape_iron'],v['metrics']['wmape_time']],rtol=0,atol=1e-14)
  if not np.array_equal(a['pred'],a['parent']) or v['selected_settings']['epochs']!=0:raise ValueError('Expected actual epoch0 identity differs')
  m=RoutingModel.load(v['model_path']);control=m.predict_control(X[a['valid_idx']],a['parent'])
  cwm=np.abs(control-a['truth']).sum(0)/np.abs(a['truth']).sum(0)
  cm=v['same_source_controls']['global_disagreement_route']['metrics']
  np.testing.assert_allclose(cwm,[cm['wmape_iron'],cm['wmape_time']],rtol=0,atol=1e-14)
  if not np.array_equal(control[:,0],a['parent'][:,0]):raise ValueError('Other target changed')
  stages=[]
  with np.load(ROOT/'data/parents_w07'/fold/'predictions.npz') as p:
   for stage,key in [('selection','selection_train_idx'),('refit','train_idx')]:
    ids=p[key].astype(int);ts=c[stage][0]['OOF_teacher_rebuilds'];splits=list(KFold(3,shuffle=True,random_state=v['seed']).split(ids))
    if len(ts)!=39:raise ValueError('Teacher count')
    for t in ts:
     fit,held=splits[t['crossfit_fold']]
     if t['fit_global_idx_sha256']!=digest_array(ids[fit]) or t['heldout_global_idx_sha256']!=digest_array(ids[held]) or not t['heldout_labels_not_passed']:raise ValueError('Teacher scope changed')
    last={k:z for k,z in c[stage][-1].items() if k!='OOF_teacher_rebuilds'}
    stages.append(dict(stage=stage,teacher_rebuilds=39,teacher_scope_hashes_recomputed=True,own_teacher_selected_epochs_range=[min(z['selected_epochs'] for z in ts),max(z['selected_epochs'] for z in ts)],first={k:z for k,z in c[stage][0].items() if k!='OOF_teacher_rebuilds'},last=last))
  row.update(model_sha256=v['model_sha256'],all_targets_exact_parent=True,global_control_score_delta=cm['score']-v['parent_metrics']['score'],global_control_metrics_recomputed_from_saved_model=True,global_control_epochs=v['selected_settings']['global_control_epochs'],stages=stages)
  observed.append(row);jobs.append(v['job_id'])
 save(ROOT/'REVIEW_44.json',dict(time=datetime.now(timezone.utc).isoformat(),batch=44,status='COMPLETE 2/2: crossfit conditional routing has no new candidate',observed=observed,findings=['Both input-conditioned gates select epoch0 using inner labels only, return bitwise parent on outer query, and do not improve W07. 78 actual teacher reconstructions per job and OOF membership hashes verified; not failed execution.','Conditional gates truly fit OOF features: dev0 selection-fit4.639->4.365s but selection4.990->5.073; dev1 fit4.881->4.651 but selection4.711->4.862. Inputweight variation .814/.800 shows learning; selected epoch0 correctly rejects non-transferring complexity.','Global same-source controls choose16/1 epochs and lose W07 .002794/.000184 localpoints. Independent predictions and metrics recomputed from actual saved model. Teacher subfold versus full-fit disagreement shift remains a plausible explanation, not experimentally isolated causality or proof every mixture architecture fails.','No unchanged routing width/rate/seed/count sweep. RESEARCH_CONTROLLER_AUDIT identifies missing real parent-dependent discovery tree, policy-code evolution and RRSI regularized proposal/critic/pruner; proposed research-control adaptation is distinct from a new scored prediction model and not yet installed or evaluated.'],LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True,not_full_Dream_RSI_RRSI=True))
 ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'));save(ROOT/'reviewed_jobs.json',sorted(set(ledger+jobs)))
 print(json.dumps({'reviewed':2,'ledger':len(set(ledger+jobs)),'new_candidates':0,'global_control_deltas':[z['global_control_score_delta'] for z in observed]}))
if __name__=='__main__':main()
