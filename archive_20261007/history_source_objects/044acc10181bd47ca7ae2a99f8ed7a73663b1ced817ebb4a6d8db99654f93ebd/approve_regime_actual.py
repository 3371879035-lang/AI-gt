"""Root engineering review of model-selected P7, then original finite paired freeze."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from freeze import freeze
H=ROOT/'model_dream/parallel_second_after_p5';E=H/'actual_engineering'
assert sha(H/'regime_risk.py')=='92269169b04ea6d604bd0ed0220f9b18d2881ac65e59f1bbbffd666fd162d6aa'
assert sha(E/'run.py')=='ef4da65c8d52e3fb892a8be40ce617790bf1691fff0b38a0574b46dbd7e51fa7'
assert sha(E/'REPORT.json')=='0d35ac415b9d7a1c7221b8131e4975b7782dd6341b317b8540635970740dc696'
for n,h in read(E/'ENGINEERING_MANIFEST.json').items():assert sha(E/n)==h
r=read(E/'REPORT.json');p=read(H/'PROPOSAL.json')
assert r['status']=='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW' and not r['outer_targets_decoded'] and not r['outer_scored']
for path,h in r['input_hashes'].items():assert sha(path)==h
for arm,a in r['arms'].items():
 assert a['same_process_cold_bitwise'] and a['fresh_process_cold_bitwise'] and a['outer_Iron_bitwise_unchanged']
 assert sha(E/arm/'model.pt')==a['model_sha256'] and sha(E/arm/'prediction.npy')==a['prediction_sha256']
 assert a['selected_settings']['epochs']==4 and len(a['refit_curves'])==5
assert r['min_available_gib']>=5
put(ROOT/'reviews/REGIME_RISK_ROOT_ENGINEERING_REVIEW.json',dict(
 status='ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED',time=now(),source_files={'regime_risk.py':sha(H/'regime_risk.py')},
 root_read_full_model_source_proposal_history_contracts_actual_harness_and_all_curves=True,
 real_smoke_report_sha256=sha(E/'REPORT.json'),actual_source_sha256=sha(E/'run.py'),synthetic_contracts=15,
 causal_change='Same fit-only covariate regimes and physical residual function: empirical mean vs fixed entropic group objective.',
 regime_assignment_equal_between_arms=True,actual_group_counts=read(E/'COMPACT.json')['arms']['mean']['group_counts'],
 actual_adversarial_gradient_weights_moved=True,training_serving_risk_gap_declared=True,
 actual_fits=4,optimizer_steps=56,budget_amendment_sha256=sha(E/'BUDGET_AMENDMENT.json'),
 hard_cap_jobs=4,formal_fit_cap=8,formal_optimizer_step_cap=800,all_development_reused=True,
 internally_selected_epochs={k:a['selected_settings']['epochs'] for k,a in r['arms'].items()},
 internal_gain_min={k:a['internal_gain_min'] for k,a in r['arms'].items()},
 minimum_actual_available_gib=r['min_available_gib'],measured_main_RSS_gib=r['max_own_rss_gib'],
 memory_estimate_gib=.5,decision='One unchanged original complete paired family; engineering internal control/treatment both gain versus parent, entropic slightly worse than control. No temperature/group/seed sweep.',
 official_feedback_for_fit=False,repeat_seed_or_parameter_only=False,benefit_established=False))
c=[dict(experiment_id='DREAM_P7_'+a.title(),family='MODEL_DREAM_P7_COVARIATE_REGIME_ENTROPIC_RISK',module='regime_risk.py',config=dict(p['config'],arm=a),exact_control='DREAM_P7_Mean',memory_estimate_gib=.5) for a in p['protocol']['arms']]
result=freeze(c,{'regime_risk.py':H/'regime_risk.py'},'MODEL_REGIME_RISK_PAIRED','REGIME_RISK_ROOT_ENGINEERING_REVIEW.json',worker_name='experiment_worker_v3.py',seed=2026100301)
assert len(result['jobs'])==4
put(H/'FORMAL_FREEZE.json',result);print(json.dumps(result))
