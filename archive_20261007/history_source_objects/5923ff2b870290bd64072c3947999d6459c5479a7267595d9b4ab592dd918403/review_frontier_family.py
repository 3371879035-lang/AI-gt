"""One source-bound complete P6/P7 family event after root reads all curves/results."""
from pathlib import Path
import sys,json,hashlib,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from research_policy import prefix_replay
specs={
 'P6':dict(arms=['PCA','SliceCovariance'],family='MODEL_DREAM_P6_INVERSE_RESIDUAL_COVARIANCE_REPRESENTATION',folder='after_heredity_feedback',module='sliced_covariance.py',name='SLICE_COVARIANCE_ROOT_RESULT_REVIEW.json',diagnosis='Supervised covariance directions are actually rebuilt and learn lower selection-fit risk, but both folds select unchanged epoch0. PCA control selects4 in dev0, improves inner0.0523875min but degrades outer0.0010711min; dev1 zero. Fixed covariance recipe has no transfer; do not rescue with slices/ridge/rank/seed. Projector motion is descriptive, not a causal instability proof.'),
 'P7':dict(arms=['Mean','Entropic'],family='MODEL_DREAM_P7_COVARIATE_REGIME_ENTROPIC_RISK',folder='parallel_second_after_p5',module='regime_risk.py',name='REGIME_RISK_ROOT_RESULT_REVIEW.json',diagnosis='Actual regime weights and physical errors reviewed under the fixed empirical-frequency entropic objective; selection and final serving use overall physical MAE. Stop current fixed recipe if it fails matched-parent/control transfer; this does not rule out all regime supervision.')}
key=sys.argv[1];s=specs[key]
ids=[f'DREAM_{key}_{arm}_dev{fold}' for arm in s['arms'] for fold in (0,1)]
results={i:read(ROOT/'results'/(i+'.json')) for i in ids};rows=[];bindings=[]
for f in ('dev0','dev1'):
 control=results[f'DREAM_{key}_{s["arms"][0]}_'+f];treat=results[f'DREAM_{key}_{s["arms"][1]}_'+f]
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
if key=='P6':assert all(x['treatment_delta_vs_W07']==0 for x in rows)
cfgs=[]
for r in results.values():
 if r['config'] not in cfgs:cfgs.append(r['config'])
win=all(x['treatment_delta_vs_W07']>0 and x['treatment_delta_vs_control']>0 for x in rows)
event=dict(event_id=f'MODEL_{key}_complete_family',family=s['family'],problem_id='P2',expected_folds=['dev0','dev1'],completed_folds=['dev0','dev1'],complete_family=True,evidence_valid=True,metric_scope='local_outer_matched_parent',training_matches_serving=key=='P6',primary_empirical_risk_matches_physical_serving=key=='P6',training_objective_explanation='P6 pure physical serving L1; P7 declared KL robust group risk intentionally differs from overall mean evaluation.',decision='promising_mechanism' if win else 'reject_recipe',diagnosis=s['diagnosis'],mean_delta_vs_exact_control=sum(x['treatment_delta_vs_control'] for x in rows)/2,mean_delta_vs_matched_parent=sum(x['treatment_delta_vs_W07'] for x in rows)/2,rejected_module_sha256=read(ROOT/'jobs'/(ids[1]+'.json'))['source_files'][s['module']],rejected_configs=cfgs,recipe_hash=hashlib.sha256(json.dumps(dict(source=results[ids[-1]]['source_hash'],config=results[ids[-1]]['config']),sort_keys=True).encode()).hexdigest(),rows=rows,result_bindings=bindings,source_proposal_sha256=sha(ROOT/'model_dream'/s['folder']/'PROPOSAL.json'),local_only=True,official_feedback_used=False,all_development_rows_previously_reused=True,dev0_engineering_replay_not_independent=True,candidate=win,large_gain_established=False,time=now())
ledger=read(ROOT/'REVIEW_LEDGER.json',[]);assert not any(e['event_id']==event['event_id'] for e in ledger)
ledger.append(event);put(ROOT/'REVIEW_LEDGER.json',ledger);put(ROOT/'reviews'/s['name'],event)
put(ROOT/'POLICY_REPLAY.json',prefix_replay(ledger));put(ROOT/'reviewed_jobs.json',sorted(set(read(ROOT/'reviewed_jobs.json',[]))|set(ids)))
print(json.dumps(dict(status=f'{key}_complete_family_reviewed',decision=event['decision'],rows=rows)))
