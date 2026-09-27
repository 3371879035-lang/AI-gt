"""Read-only independent evidence verification of the frozen R06 development batch."""
from pathlib import Path
import json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=ROOT/'work/structural_dream_20260927_r06_exact'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
checks=[];hashes={};scoped=[]
for fold in ['dev0','dev1','dev2']:
 p=read(BASE/'runs'/fold/'PROTOCOL.json');batch=read(BASE/'runs'/fold/'BATCH.json')
 for source,digest in {**p['inputs'],**batch['source_hashes']}.items():
  assert sha(ROOT/source)==digest,source
  hashes[source]=digest
 train=p['fold']['train'];valid=p['fold']['valid'];assert set(train).isdisjoint(valid)
 for seed in [260927,260928]:
  rd=BASE/'runs'/fold/'jobs'/f'E_exact_sparse_residual_s{seed}';cd=BASE/'runs'/fold/'jobs'/f'E_exact_control_s{seed}';bd=BASE/'runs'/fold/'jobs'/f'champion_expert_{seed}'
  r=read(rd/'result.json');c=read(cd/'result.json');b=read(bd/'result.json');m=r['learner'];i=m['inner']
  for path,result in [(rd,r),(cd,c),(bd,b)]:assert sha(path/'prediction.npz')==result['prediction_sha256']
  with np.load(rd/'prediction.npz') as raw,np.load(cd/'prediction.npz')as control,np.load(bd/'prediction.npz')as champion:
   for a in [raw,control,champion]:assert a['train'].tolist()==train and a['valid'].tolist()==valid
   np.testing.assert_array_equal(raw['main_eval_predictions'],control['raw'])
   np.testing.assert_array_equal(raw['main_train_predictions'],control['train_predictions'])
   np.testing.assert_array_equal(control['raw'],champion['raw'])
   np.testing.assert_array_equal(control['train_predictions'],champion['train_predictions'])
   assert m['main_state_before']==m['main_state_after']==c['learner']['fitted_state_sha256']
   assert i['main_state_before']==i['main_state_after']==i['main']['fitted_state_sha256']
   assert m['main']['fitted_state_sha256']==c['learner']['fitted_state_sha256']
   n=len(train);itr=set(m['inner_train_indices']);ist=set(m['inner_stop_indices']);assert itr.isdisjoint(ist)and itr|ist==set(range(n))
   assert set(i['main']['main_training_indices'])==itr
   ntr=set(i['main']['main_selection_train_indices']);nva=set(i['main']['main_selection_stop_indices']);assert ntr.isdisjoint(nva)and ntr|nva==itr and not(ntr|nva)&ist
   assert set(m['main']['main_training_indices'])==set(range(n))
   ftr=set(m['main']['main_selection_train_indices']);fva=set(m['main']['main_selection_stop_indices']);assert ftr.isdisjoint(fva)and ftr|fva==set(range(n))
   # Map every fitting/selection row to the original official-train index.
   touched={train[j]for j in itr|ist|ntr|nva|ftr|fva};assert touched.isdisjoint(valid)
   assert not m['evaluation_labels_used']and not m['evaluation_features_used_for_fitting']
   assert m['residual_selected_epochs']==i['residual_selected_epochs']
   for stage in [m,i]:
    for scope in ['evaluation_clipping','training_clipping']:assert stage[scope]['clipped_values']==0
   zero=m['residual_selected_epochs']==0
   if zero:
    np.testing.assert_array_equal(raw['raw'],control['raw']);np.testing.assert_array_equal(raw['train_predictions'],control['train_predictions']);assert m['optimizer_steps']==0
   raw_d=r['active_target_diagnostics'];control_d=c['active_target_diagnostics'];before=i['curve'][0]['inner_stop_normalized_mae'];best=i['best_inner_stop_normalized_mae'];last=i['curve'][-1]['inner_stop_normalized_mae']
   checks.append(dict(fold=fold,seed=seed,main_identity_exact=True,nested_boundaries_disjoint=True,frozen_hashes_exact=True,zero_residual=zero,residual_epochs=m['residual_selected_epochs'],main_epochs=m['main_selected_epochs'],raw_time_train_wmape=raw_d['training_wmape'],raw_time_outer_wmape=raw_d['evaluation_wmape'],control_train_wmape=control_d['training_wmape'],control_outer_wmape=control_d['evaluation_wmape'],train_wmape_change=raw_d['training_wmape']-control_d['training_wmape'],outer_wmape_change=raw_d['evaluation_wmape']-control_d['evaluation_wmape'],residual_raw_evaluation_contribution_minutes=m['residual_eval_contribution_mae'],inner_epoch0_stop_loss=before,inner_best_stop_loss=best,inner_last_stop_loss=last,outer_max_abs_log_correction=m['evaluation_clipping']['max_abs_log_correction'],training_max_abs_log_correction=m['training_clipping']['max_abs_log_correction'],candidate_prediction_sha=r['prediction_sha256']))
out=dict(scope='Six development fold/seed candidates only; no confirmation/test inputs',checks=checks,verified_input_source_hashes=hashes,no_training_launched=True)
(HERE/'RECEIPT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(checks,indent=2))
