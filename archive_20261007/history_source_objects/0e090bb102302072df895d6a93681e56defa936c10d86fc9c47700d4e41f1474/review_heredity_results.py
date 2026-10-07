"""Root personally read full paired P5 source/results/curves; complete event."""
from pathlib import Path
import sys,json,hashlib,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from research_policy import prefix_replay
ids=[f'DREAM_P5_{arm}_dev{fold}' for arm in ('Independent','Heredity') for fold in (0,1)]
results={i:read(ROOT/'results'/(i+'.json')) for i in ids};rows=[];bindings=[]
for f in ('dev0','dev1'):
 control=results['DREAM_P5_Independent_'+f];treat=results['DREAM_P5_Heredity_'+f]
 row=dict(fold=f,control_delta_vs_W07=control['score_delta_vs_same_local_parent'],treatment_delta_vs_W07=treat['score_delta_vs_same_local_parent'],treatment_delta_vs_control=treat['metrics']['score']-control['metrics']['score'])
 for arm,r in [('control',control),('treatment',treat)]:
  assert r['status']=='completed' and r['seed']==2026100301 and not r['outer_labels_used_for_selection']
  j=read(ROOT/'jobs'/(r['job_id']+'.json'));curve=read(r['curves_path']);e=r['selected_settings']['epochs']
  for n,h in j['source_files'].items():assert sha(Path(j['source_directory'])/n)==h
  for k in ('source_hash','seed','dataset_sha256','protocol_sha256','parent_recipe_hash'):assert j[k]==r[k]
  assert sha(r['model_path'])==r['model_sha256'] and len(curve['refit'])==e+1
  chosen=next(x for x in curve['selection'] if x['epoch']==e)
  assert math.isclose(chosen['selection_time_mae_min'],min(x['selection_time_mae_min'] for x in curve['selection']),abs_tol=1e-10)
  cold=read(ROOT/'artifacts'/r['job_id']/'FRESH_COLD_REPLAY.json');assert cold['fresh_process_bitwise'] and not cold['labels_accessed'] and cold['Iron_bitwise_matched_parent']
  row[arm]=dict(selected_epoch=e,selection_epochs=len(curve['selection'])-1,initial_fit_min=curve['selection'][0]['fit_time_mae_min'],last_fit_min=curve['selection'][-1]['fit_time_mae_min'],initial_inner_min=curve['selection'][0]['selection_time_mae_min'],selected_inner_min=chosen['selection_time_mae_min'],last_inner_min=curve['selection'][-1]['selection_time_mae_min'],refit_initial_fit_min=curve['refit'][0]['fit_time_mae_min'],refit_last_fit_min=curve['refit'][-1]['fit_time_mae_min'],outer_mae_min=r['metrics']['mae'][1],parent_outer_mae_min=r['parent_metrics']['mae'][1],fresh_cold_bitwise=True)
  bindings.append(dict(job=r['job_id'],result_sha256=sha(ROOT/'results'/(r['job_id']+'.json')),curve_sha256=sha(r['curves_path']),cold_sha256=sha(ROOT/'artifacts'/r['job_id']/'FRESH_COLD_REPLAY.json'),source_hash=r['source_hash']))
 rows.append(row)
assert rows[0]['treatment_delta_vs_W07']<0 and rows[1]['treatment_delta_vs_W07']==0
cfgs=[r['config'] for r in results.values()];unique=[]
for c in cfgs:
 if c not in unique:unique.append(c)
event=dict(event_id='MODEL_HEREDITY_complete_family',family='MODEL_DREAM_P5_MAIN_ELIGIBILITY_PAIR_TOPOLOGY',problem_id='P2',expected_folds=['dev0','dev1'],completed_folds=['dev0','dev1'],complete_family=True,evidence_valid=True,metric_scope='local_outer_matched_parent',training_matches_serving=True,primary_empirical_risk_matches_physical_serving=True,training_loss_is_pure_serving_risk=False,training_objective_explanation='Declared stochastic topology regularizer; deterministic physical serving evaluation. This gap is explicit, not an unreported implementation defect.',decision='reject_recipe',diagnosis='Heredity improves dev0 against samegraphcontrol by0.00132109 score, yet both degrade matchedW07; dev1 selects exactepoch0. Genuine topology movement does not establish generalization.',root_reason='Initial fit decrease during selection did not persist after ownrefit: selected1 refit TimeMAE slightly rises, then dev0 outer worsens. Stop this fixed recipe, not every interaction topology; no rank/lr/cost/seed rescue.',mean_delta_vs_exact_control=sum(x['treatment_delta_vs_control'] for x in rows)/2,mean_delta_vs_matched_parent=sum(x['treatment_delta_vs_W07'] for x in rows)/2,rejected_module_sha256=read(ROOT/'jobs/DREAM_P5_Heredity_dev0.json')['source_files']['heredity.py'],rejected_configs=unique,recipe_hash=hashlib.sha256(json.dumps(dict(source=results['DREAM_P5_Heredity_dev0']['source_hash'],config=results['DREAM_P5_Heredity_dev0']['config']),sort_keys=True).encode()).hexdigest(),rows=rows,result_bindings=bindings,source_proposal_sha256=sha(ROOT/'model_dream/independent_frontier/next_open_source/PROPOSAL.json'),local_only=True,official_feedback_used=False,all_development_rows_previously_reused=True,dev0_engineering_replay_not_independent=True,candidate=False,large_gain_established=False,time=now())
ledger=read(ROOT/'REVIEW_LEDGER.json',[]);assert not any(e['event_id']==event['event_id'] for e in ledger)
ledger.append(event);put(ROOT/'REVIEW_LEDGER.json',ledger);put(ROOT/'reviews/HEREDITY_ROOT_RESULT_REVIEW.json',event)
put(ROOT/'POLICY_REPLAY.json',prefix_replay(ledger));put(ROOT/'reviewed_jobs.json',sorted(set(read(ROOT/'reviewed_jobs.json',[]))|set(ids)))
print(json.dumps(dict(status='P5_complete_family_reviewed_fixed_recipe_rejected',rows=rows)))
