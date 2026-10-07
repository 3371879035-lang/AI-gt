"""Root-read evidence closure: complete P8 outer family and P9 internal pair."""
from pathlib import Path
import sys,json,hashlib,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from research_policy import prefix_replay
ids=[f'DREAM_P8_{a}_dev{f}' for a in ('OnePass','TiedDepth') for f in (0,1)]
results={i:read(ROOT/'results'/(i+'.json')) for i in ids};rows=[];bindings=[]
for fold in ('dev0','dev1'):
 c=results['DREAM_P8_OnePass_'+fold];t=results['DREAM_P8_TiedDepth_'+fold]
 row=dict(fold=fold,control_delta_vs_W07=c['score_delta_vs_same_local_parent'],treatment_delta_vs_W07=t['score_delta_vs_same_local_parent'],treatment_delta_vs_control=t['metrics']['score']-c['metrics']['score'])
 for arm,r in [('control',c),('treatment',t)]:
  j=read(ROOT/'jobs'/(r['job_id']+'.json'));curve=read(r['curves_path']);e=r['selected_settings']['epochs']
  assert r['status']=='completed' and not r['outer_labels_used_for_selection'] and not r['official_scores_used_for_fit_calibration_or_reward']
  for n,h in j['source_files'].items():assert sha(Path(j['source_directory'])/n)==h
  for k in ('source_hash','seed','dataset_sha256','protocol_sha256','parent_recipe_hash'):assert j[k]==r[k]
  assert sha(r['model_path'])==r['model_sha256'] and len(curve['refit'])==e+1
  chosen=next(x for x in curve['selection'] if x['epoch']==e)
  assert math.isclose(chosen['selection_time_mae_min'],min(x['selection_time_mae_min'] for x in curve['selection']),abs_tol=1e-10)
  cold_path=ROOT/'artifacts'/r['job_id']/'FRESH_COLD_REPLAY.json';cold=read(cold_path)
  assert cold['fresh_process_bitwise'] and not cold['labels_accessed'] and cold['Iron_bitwise_matched_parent']
  row[arm]=dict(selected_epoch=e,selection_epochs=len(curve['selection'])-1,initial_fit_min=curve['selection'][0]['fit_time_mae_min'],last_fit_min=curve['selection'][-1]['fit_time_mae_min'],cold_initial_inner_min=curve['selection'][0]['selection_time_mae_min'],selected_inner_min=chosen['selection_time_mae_min'],last_inner_min=curve['selection'][-1]['selection_time_mae_min'],refit_last_fit_min=curve['refit'][-1]['fit_time_mae_min'],outer_mae_min=r['metrics']['mae'][1],parent_outer_mae_min=r['parent_metrics']['mae'][1],fresh_cold_bitwise=True,diagnostics=curve['refit_diagnostics'])
  bindings.append(dict(job=r['job_id'],result_sha256=sha(ROOT/'results'/(r['job_id']+'.json')),curve_sha256=sha(r['curves_path']),cold_sha256=sha(cold_path),source_hash=r['source_hash']))
 rows.append(row)
event=dict(event_id='MODEL_P8_complete_family',family='MODEL_DREAM_P8_COLD_CONTRACTIVE_TIED_DEPTH',problem_id='P2',expected_folds=['dev0','dev1'],completed_folds=['dev0','dev1'],complete_family=True,evidence_valid=True,metric_scope='local_outer_matched_parent',training_matches_serving=True,primary_empirical_risk_matches_physical_serving=True,decision='reject_recipe',diagnosis='Cold full Time functions trained and selected nonzero epochs. Tied depth improves samegraph control on dev0 but degrades dev1; both folds substantially below matched W07. Later fit continues falling while inner worsens after best. Gradient/contraction real, not inert or insufficient unroll. Stop fixed dense recipe, no steps/contraction/width/lr/seed rescue; this does not prove noise floor or all cold functions impossible.',mean_delta_vs_exact_control=sum(x['treatment_delta_vs_control'] for x in rows)/2,mean_delta_vs_matched_parent=sum(x['treatment_delta_vs_W07'] for x in rows)/2,rejected_module_sha256='32fa7d2b5acbd716c62b2ac18f69dd32de4a486f3b283ad8eb28edb315392462',rejected_configs=[results[ids[0]]['config'],results[ids[-1]]['config']],recipe_hash=hashlib.sha256(json.dumps(dict(source=results[ids[-1]]['source_hash'],config=results[ids[-1]]['config']),sort_keys=True).encode()).hexdigest(),rows=rows,result_bindings=bindings,source_proposal_sha256=sha(ROOT/'model_dream/after_p6_feedback/PROPOSAL.json'),local_only=True,official_feedback_used=False,all_development_rows_previously_reused=True,dev0_engineering_replay_not_independent=True,candidate=False,large_gain_established=False,root_read_full_source_all_results_and_selection_refit_curves=True,time=now())
ledger=read(ROOT/'REVIEW_LEDGER.json',[])
assert not any(v['event_id']==event['event_id'] for v in ledger)
ledger.append(event);put(ROOT/'REVIEW_LEDGER.json',ledger);put(ROOT/'reviews/CONTRACTIVE_DEPTH_ROOT_RESULT_REVIEW.json',event)
put(ROOT/'POLICY_REPLAY.json',prefix_replay(ledger));put(ROOT/'reviewed_jobs.json',sorted(set(read(ROOT/'reviewed_jobs.json',[]))|set(ids)))

H=ROOT/'model_dream/after_p7_feedback';E=H/'actual_engineering';report=read(E/'REPORT.json')
assert report['status']=='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW'
assert not report['outer_targets_decoded'] and not report['outer_scored'] and report['min_available_gib']>=5
assert sha(H/'median_memory.py')=='07be99cee9aaf7306c01ad3688b5c877f1b6258bb5f12354d2731957b9925d4e'
assert sha(E/'run.py')==report['helper_sha256']=='2ed4c9140929509b4a98ea98e1f56cc951e97cd243c82e81313ece82ab48edaf'
for p,h in report['input_hashes'].items():assert sha(p)==h
arms={};epochs=0
for arm,a in report['arms'].items():
 assert a['same_process_cold_bitwise'] and a['fresh_process_cold_bitwise'] and a['outer_Iron_bitwise_unchanged']
 assert sha(E/arm/'model.pt')==a['model_sha256'] and sha(E/arm/'prediction.npy')==a['prediction_sha256']
 e=a['selected_settings']['epochs'];s=a['selection_curves'];f=a['refit_curves']
 assert e==min(s,key=lambda v:v['selection_time_mae_min'])['epoch'] and f[-1]['epoch']==e and len(f)==e+1
 assert a['selection_fit_state']['support_rows']==1100 and a['refit_fit_state']['support_rows']==1376
 assert a['selection_fit_state']['support_Time_sha256']!=a['refit_fit_state']['support_Time_sha256']
 for key in ('selection_fit_CDF','refit_fit_CDF','selection_cdf','refit_cdf'):
  assert a[key]['density_floor_fraction']==0 and a[key]['max_median_CDF_residual']<1e-5
 epochs+=s[-1]['epoch']+f[-1]['epoch']
 arms[arm]=dict(selected_settings=a['selected_settings'],cold_initial_inner_min=a['selection_cold_initial_time_mae_min'],selected_inner_min=a['selected_time_mae_min'],selection_initial_fit_min=s[0]['fit_time_mae_min'],selection_last_fit_min=s[-1]['fit_time_mae_min'],selection_last_inner_min=s[-1]['selection_time_mae_min'],refit_initial_fit_min=f[0]['fit_time_mae_min'],refit_last_fit_min=f[-1]['fit_time_mae_min'],selection_diagnostics=a['selection_diagnostics'],refit_diagnostics=a['refit_diagnostics'],CDF_diagnostics={k:a[k] for k in ('selection_fit_CDF','refit_fit_CDF','selection_cdf','refit_cdf')},phase_reports=a['phase_reports'],same_process_cold_bitwise=True,fresh_process_cold_bitwise=True,model_sha256=a['model_sha256'],prediction_sha256=a['prediction_sha256'])
assert epochs<=320
compact=dict(status='ROOT_REVIEWED_PAIRED_DEV0_INTERNAL_NEGATIVE',time=now(),report_sha256=sha(E/'REPORT.json'),helper_sha256=report['helper_sha256'],source_files=report['source_hashes'],parent_inner_MAE_min=report['selection_W07_time_mae_min'],arms=arms,actual_fits=4,actual_epochs_total=epochs,actual_seconds=report['seconds'],peak_own_RSS_gib=report['max_own_rss_gib'],minimum_available_gib=report['min_available_gib'],outer_scored=False,local_only=True,all_development_reused=True)
put(E/'COMPACT.json',compact)
review=dict(**compact,event_id='MODEL_P9_COMPLETE_DEV0_INTERNAL_PAIR',family='MODEL_DREAM_P9_CONDITIONAL_MEDIAN_MEMORY',problem_id='P2',complete_internal_pair=True,complete_formal_family=False,metric_scope='internal_selection_only',policy_numeric_reward_emitted=False,root_read_full_source_helper_report_all_selection_refit_curves_CDF_and_resource_evidence=True,decision='STOP_fixed_recipe_before_formal',diagnosis='Both learned fit-label retrieval functions improve greatly over own cold initial functions yet remain ~2.65-2.70min behind matched parent. Median is worse than mean by0.0455885min, while its CDF residual and density certificates are numerically healthy. At80budget curves mostly still descend, so convergence or noise floor is NOT established. Stop this current fixed recipe, return complete engineering evidence to model for structural diagnosis; do not scan seed/bandwidth/width/lr/epoch merely for CPU load.',candidate=False,official_feedback_used=False)
put(ROOT/'reviews/MEDIAN_MEMORY_ROOT_ENGINEERING_RESULT_REVIEW.json',review)
el=read(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',[])
assert not any(v['event_id']==review['event_id'] for v in el)
el.append(dict(event_id=review['event_id'],family=review['family'],problem_id='P2',family_complete=False,complete_internal_pair=True,metric_scope='internal_selection_only',root_review_sha256=sha(ROOT/'reviews/MEDIAN_MEMORY_ROOT_ENGINEERING_RESULT_REVIEW.json'),policy_reward_emitted=False,outer_scored=False,time=now()))
put(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',el)
print(json.dumps(dict(status='ROOT_P8_FULL_FAMILY_P9_INTERNAL_PAIR_REVIEWED',P8_rows=rows,P9_epochs=epochs,P9_median_minus_mean_inner_min=arms['median']['selected_inner_min']-arms['mean']['selected_inner_min'])))
