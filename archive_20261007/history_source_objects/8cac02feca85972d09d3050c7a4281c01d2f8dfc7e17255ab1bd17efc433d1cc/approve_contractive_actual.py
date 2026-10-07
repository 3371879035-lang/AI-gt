"""Root-reviewed full real P8 gate and its one original finite paired family."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from freeze import freeze
H=ROOT/'model_dream/after_p6_feedback';E=H/'actual_engineering'
assert sha(H/'contractive_depth.py')=='32fa7d2b5acbd716c62b2ac18f69dd32de4a486f3b283ad8eb28edb315392462'
assert sha(E/'run.py')=='f25807cf2556793e95fb07e461bd84938cd5dfb3a19f532e616a24d1e21f8980'
r=read(E/'REPORT.json');p=read(H/'PROPOSAL.json')
assert r['status']=='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW'
assert not r['outer_targets_decoded'] and not r['outer_scored']
assert r['min_sampled_available_gib']>=5
for path,h in r['input_hashes'].items():assert sha(path)==h
epochs=0
for arm,a in r['arms'].items():
    assert a['same_process_cold_bitwise'] and a['fresh_process_cold_bitwise'] and a['outer_Iron_bitwise_unchanged']
    assert sha(E/arm/'model.pt')==a['model_sha256'] and sha(E/arm/'prediction.npy')==a['prediction_sha256']
    assert sha(a['curves_path'])==a['curves_sha256']
    c=read(a['curves_path']);ep=a['selected_settings']['epochs']
    assert ep==min(c['selection'],key=lambda x:x['selection_time_mae_min'])['epoch']
    assert c['refit'][-1]['epoch']==ep and len(c['refit'])==ep+1
    assert a['actual_float32_max_recurrent_singular_value']<=.80002
    for d in a['physical_mae_gradient_probe']['derivatives']:
        assert d['no_absolute_loss_kink_crossed'] and d['absolute_error']<=1e-5+1e-4*max(abs(d['analytic']),abs(d['finite_difference']))
    epochs+=c['selection'][-1]['epoch']+c['refit'][-1]['epoch']
review=dict(status='ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED',time=now(),source_files={'contractive_depth.py':sha(H/'contractive_depth.py')},
    root_read_full_source_proposal_history_tests_actual_helper_report_all_selection_refit_curves_derivatives=True,
    real_smoke_report_sha256=sha(E/'REPORT.json'),actual_source_sha256=sha(E/'run.py'),
    budget_amendment_sha256=sha(E/'BUDGET_AMENDMENT.json'),synthetic_contracts=10,
    causal_change='Same active cold full-function graph and initialization: one versus16 contractive tied nonlinear latent updates.',
    internally_selected_epochs={a:v['selected_settings']['epochs'] for a,v in r['arms'].items()},
    actual_fit_count=4,actual_epochs_total=epochs,actual_parent_inner_MAE_min=r['selection_W07_time_mae_min'],
    actual_cold_inner_MAE_min={a:v['selected_time_mae_min'] for a,v in r['arms'].items()},
    treatment_vs_control_inner_gain_min=r['arms']['one_pass']['selected_time_mae_min']-r['arms']['tied_depth']['selected_time_mae_min'],
    mechanism_gradient_and_contraction_measured=True,fit_inner_gap_observed=True,
    decision='Original complete four-job family only to evaluate whether real paired depth improvement transfers; both cold functions currently weaker than W07. No claim candidate or parent improvement; no seed/lr/steps/contraction/width rescue.',
    hard_cap_jobs=4,formal_fit_cap=8,formal_epoch_cap=2048,all_development_reused=True,
    minimum_actual_available_gib=r['min_sampled_available_gib'],measured_peak_own_RSS_gib=r['peak_own_rss_gib'],memory_estimate_gib=.65,
    official_feedback_for_fit=False,repeat_seed_or_parameter_only=False,benefit_established=False)
put(ROOT/'reviews/CONTRACTIVE_DEPTH_ROOT_ENGINEERING_REVIEW.json',review)
candidates=[dict(experiment_id='DREAM_P8_'+('OnePass' if arm=='one_pass' else 'TiedDepth'),family=p['family'],module='contractive_depth.py',
    config={**p['config_common'],'arm':arm},exact_control='DREAM_P8_OnePass',memory_estimate_gib=.65,requires_warm_experts=False) for arm in p['arms']]
f=freeze(candidates,{'contractive_depth.py':H/'contractive_depth.py'},'MODEL_CONTRACTIVE_DEPTH_PAIRED','CONTRACTIVE_DEPTH_ROOT_ENGINEERING_REVIEW.json',worker_name='experiment_worker_v3.py',seed=p['seed'])
assert len(f['jobs'])==4
put(H/'FORMAL_FREEZE.json',f)
print(json.dumps(f))
