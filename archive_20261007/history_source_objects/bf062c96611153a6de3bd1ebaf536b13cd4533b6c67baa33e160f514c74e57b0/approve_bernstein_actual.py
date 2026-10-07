"""Close the model's original bounded Iron comparison, without a rescue sweep."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from freeze import freeze
H=ROOT/'model_dream/parallel_third_open';E=H/'actual_engineering'
assert sha(H/'bernstein_iron.py')=='50494d74f82ad8af930ca9cb015f6a0be70ec303cc81528f6dd6a28a52b6c6b7'
assert sha(E/'run.py')=='ec25a678157887f4697b1f8db4ed36c1024fb35499fae67f784fdceaaafb7252'
r=read(E/'REPORT.json');p=read(H/'PROPOSAL.json')
assert r['status']=='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW'
assert not r['outer_targets_decoded'] and not r['outer_scored']
assert r['total_executed_epochs']<=720 and r['min_sampled_available_gib']>=5
for path,h in r['input_hashes'].items():assert sha(path)==h
for arm,a in r['arms'].items():
    assert a['same_cold_bitwise'] and a['fresh_cold_bitwise']
    assert a['Time_bitwise_exact_parent'] and a['parent_Iron_numerically_unused']
    assert sha(E/arm/'model.pt')==a['model_sha256']
    assert sha(E/arm/'prediction.npy')==a['prediction_sha256']
    path=E/(arm+'_CURVES.json');assert sha(path)==a['curves_sha256']
    c=read(path);ep=a['selected_settings']['epochs']
    assert ep==min(c['selection'],key=lambda q:q['selection_iron_mae_t'])['epoch']
    assert c['refit'][-1]['epoch']==ep and len(c['refit'])==ep+1
review=dict(status='ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED',time=now(),
    source_files={'bernstein_iron.py':sha(H/'bernstein_iron.py')},
    root_read_full_source_proposal_history_tests_actual_helper_report_all_selection_refit_curves=True,
    real_smoke_report_sha256=sha(E/'REPORT.json'),actual_source_sha256=sha(E/'run.py'),
    causal_change='Cold full Iron oblique Bernstein channels: signed versus positive channel increments, same initialized function and capacity.',
    independent_model_original_protocol_sha256=sha(H/'PROPOSAL.json'),
    decision='One unchanged original four-job paired twofold comparison; both internal Iron functions currently much weaker than W07. No additional seeds, clocks or parameters.',
    caveats=['Signed control stayed positive on observed trajectory; shape exclusion was inactive, derivative conditioning differs.',
             'Near-budget minimum is not convergence or a noise floor.',
             'All development reused; replayed dev0 is not independent confirmation.'],
    actual_parent_inner_Iron_MAE_t=r['selection_W07_iron_mae_t'],
    actual_inner_Iron_MAE_t={a:v['selected_iron_mae_t'] for a,v in r['arms'].items()},
    actual_executed_epochs=r['total_executed_epochs'],hard_cap_jobs=4,formal_fit_cap=8,formal_epoch_cap=1440,
    minimum_actual_available_gib=r['min_sampled_available_gib'],measured_peak_own_RSS_gib=r['peak_own_rss_gib'],memory_estimate_gib=.65,
    official_feedback_for_fit=False,repeat_seed_or_parameter_only=False,benefit_established=False)
put(ROOT/'reviews/BERNSTEIN_IRON_ROOT_ENGINEERING_REVIEW.json',review)
candidates=[dict(experiment_id='DREAM_P10_'+arm.title(),family=p['id'],module='bernstein_iron.py',
    config={**p['config_common'],'arm':arm},exact_control='DREAM_P10_Signed',memory_estimate_gib=.65,requires_warm_experts=False) for arm in p['arms']]
f=freeze(candidates,{'bernstein_iron.py':H/'bernstein_iron.py'},'MODEL_BERNSTEIN_IRON_PAIRED','BERNSTEIN_IRON_ROOT_ENGINEERING_REVIEW.json',worker_name='experiment_worker_v3.py',seed=p['seed'])
assert len(f['jobs'])==4
put(H/'FORMAL_FREEZE.json',f)
print(json.dumps(f))
