"""Root-read evidence gates for one actual acceleration probe and two model proposals."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from freeze import freeze

A=ROOT/'model_execution/cpu_parallel/analytic_head';E=A/'actual_benchmark'
assert sha(E/'ACTUAL_REPORT.json')=='048dc1ba745f2dc01115cadcba3e4eeeda6994c7ec07df8cf612dd52179f90be'
assert sha(E/'benchmark.py')=='b921b662bbbb290e1d3f852f68b66ec9d51c0b0523cffed20519c49af65dc73d'
r=read(E/'ACTUAL_REPORT.json')
assert r['status']=='ACTUAL64_X_ONLY_ANALYTIC_PARITY_PASS_PENDING_ROOT_REVIEW'
for k in ('targets_decoded','teacher_fits','BODY_updated','official_label_learning','scoring','live_D1_changed'):assert r[k] is False
assert r['model_states_unchanged'] and r['theta_unchanged'] and r['threads_drained']
for n,h in r['source_files'].items():assert sha(A/n)==h
assert r['root_review_sha256']==sha(ROOT/'reviews/ANALYTIC_HEAD_SOURCE_ROOT_REVIEW.json')
assert r['preset_relative_l2']==1e-5 and r['preset_tensor_eps_multiplier']==16
for engine,v in r['forward'].items():assert v['anchor_bitwise'] and v['raw96_bitwise'] and v['finite']
for v in r['arbitrary_VJP'].values():assert v['pass'] and v['all_tensor_absolute_pass'] and v['relative_l2_pass']
for v in r['implicit'].values():
    assert v['gradient']['pass'] and v['stopped_gradient']['pass'] and v['certificates_exact'] and v['smooth_transfer_exact']
    assert all(c['converged'] and c['stationarity_linf']<=1e-10 and c['adjoint_residual_linf']<=1e-10 for c in v['certificates'])
assert r['resources']['min_available_bytes']>=5*2**30 and not r['resources']['reserve_violation']
assert all(v['all_member_states_restored'] for v in r['thread_runtime'].values())
for v in r['thread_runtime'].values():
    assert v['min_observed_available_bytes']>=5*2**30
    assert all(t['admitted']<=t['observed_cores'] for t in v['admission_history'])
speed=r['phases']['golden_synthetic_full_stopped_implicit64']['wall_seconds']/r['phases']['thread_auto_synthetic_full_stopped_implicit64']['wall_seconds']
put(ROOT/'reviews/ANALYTIC_HEAD_ACTUAL_ROOT_REVIEW.json',dict(
 status='ROOT_ACTUAL64_X_ONLY_FORWARD_BITWISE_DERIVATIVE_TOLERANCE_REVIEWED',time=now(),
 actual_report_sha256=sha(E/'ACTUAL_REPORT.json'),public_report_sha256=sha(E/'PUBLIC_REPORT.json'),benchmark_sha256=sha(E/'benchmark.py'),source_files=r['source_files'],
 root_read_full_benchmark_source_and_full_public_report_and_actual_fields=True,
 actual_scope=r['scope'],fixed_rows=64,real_teacher_models=57,official_targets_decoded=False,
 full_training_speedup_established=False,finite_synthetic_probe_phase_speedup=speed,
 finite_phase_wall_seconds=[r['phases']['golden_synthetic_full_stopped_implicit64']['wall_seconds'],r['phases']['thread_auto_synthetic_full_stopped_implicit64']['wall_seconds']],
 auto_phase_mean_own_cores=r['phases']['thread_auto_synthetic_full_stopped_implicit64']['mean_own_core_equivalents'],
 observed_threads=r['thread_runtime']['thread_auto']['observed_thread_ids'],cpu_saturated=False,
 gradient_bitwise=False,gradient_numerical_gate_fixed_before_actual=True,
 minimum_available_gib=r['resources']['min_available_bytes']/2**30,
 future_reviewed_adapter_allowed=True,live_D1_modification_or_repeat_failed_recipe_allowed=False,
 scientific_benefit_established=False,conclusion='Analytical reuse is a substantial compute improvement for this measured finite derivative phase; thread count is not busy-core count. Future source integration needs its own bound adapter, no changes to live D1.'))

P=ROOT/'model_dream/parallel_second_after_p5'
manifest=read(P/'SOURCE_MANIFEST.json')
for n,h in manifest.items():assert sha(P/n)==h
for b in read(P/'HISTORY_BINDINGS.json')['bindings']:assert sha(b['path'])==b['sha256']
assert sha(P/'regime_risk.py')=='92269169b04ea6d604bd0ed0220f9b18d2881ac65e59f1bbbffd666fd162d6aa'
assert all(read(P/'SYNTHETIC_REPORT.json')['checks'].values())
amend=read(P/'actual_engineering/BUDGET_AMENDMENT.json')
assert amend['scientific_recipe_changed'] is False and amend['total_ceiling']=={'fits':12,'maximum_optimizer_steps':1200}
put(ROOT/'reviews/REGIME_RISK_SOURCE_ROOT_REVIEW.json',dict(
 status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),
 source_files={n:h for n,h in manifest.items() if not n.endswith('.pt')},
 root_read_full_source_proposal_synthetic_contracts_history_bindings_model_decision=True,
 root_read_allocation_amendment=True,budget_amendment_sha256=sha(P/'actual_engineering/BUDGET_AMENDMENT.json'),
 synthetic_contracts=15,causal_change='Same fit-only X clustering, same physical residual MLP: empirical mean risk vs KL-regularized worst-regime entropic risk.',
 bounded_history_coverage=True,regimes_not_future_or_synthetic_time=True,temperature_fixed=.02,
 seed=2026100301,formal_jobs_authorized=False,
 engineering_scope='One paired dev0 original worker.learning_calls selection→ownrefit; tr-only targets with outer y NaN; group assignments and risk diagnostics local-only; no outer score.',
 engineering_allocation=amend['separate_engineering_allocation'],formal_allocation=amend['formal_allocation'],
 minimum_available_GiB=5,preimport_available_GiB=5.9,all_development_reused=True,benefit_established=False))

H=ROOT/'model_dream/after_heredity_feedback';E=H/'actual_engineering'
assert sha(E/'REPORT.json')=='33ecfc17eec3305400b6a977e952312e41d64f21db918866f74027bc7bd888bc'
assert sha(E/'run.py')=='bd5912e1e3b61e9415e65db8828d1bfe9f6161cb07e2070f54078998e1357b0d'
assert sha(H/'sliced_covariance.py')=='679c5fa2a11e6b3edc5848d7880320d5bec361a08afe031e2b70f81693bfbd61'
r=read(E/'REPORT.json');p=read(H/'PROPOSAL.json')
assert r['status']=='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW' and not r['outer_targets_decoded'] and not r['outer_scored']
for path,h in r['input_hashes'].items():assert sha(path)==h
for arm,a in r['arms'].items():
    assert a['same_process_cold_bitwise'] and a['fresh_process_cold_bitwise'] and a['outer_Iron_bitwise_unchanged']
    assert sha(E/arm/'model.pt')==a['model_sha256'] and sha(E/arm/'prediction.npy')==a['prediction_sha256']
    assert len(a['refit_curves'])==a['selected_settings']['epochs']+1
assert r['min_available_gib']>=5 and r['arms']['pca']['selected_settings']['epochs']==4 and r['arms']['slice_covariance']['selected_settings']['epochs']==0
put(ROOT/'reviews/SLICE_COVARIANCE_ROOT_ENGINEERING_REVIEW.json',dict(
 status='ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED',time=now(),source_files={'sliced_covariance.py':sha(H/'sliced_covariance.py')},
 root_read_full_model_source_synthetic_history_and_actual_harness_and_all_selection_refit_curves=True,
 actual_source_sha256=sha(E/'run.py'),real_smoke_report_sha256=sha(E/'REPORT.json'),proposal_sha256=sha(H/'PROPOSAL.json'),synthetic_contract_groups=11,
 causal_change='Fit-only supervised inverse residual covariance subspace vs unsupervised PCA at identical dimensional budget/head/init/physical objective.',
 exact_control='DREAM_P6_PCA',measured_memory_gib=r['max_own_rss_gib'],minimum_available_gib=r['min_available_gib'],
 internally_selected_epochs={k:v['selected_settings']['epochs'] for k,v in r['arms'].items()},
 internal_gain_min={k:v['internal_gain_min'] for k,v in r['arms'].items()},
 representation_motion_descriptive_not_causal=True,all_development_reused=True,
 decision='One original fixed complete four-job comparison, including promising PCA control; no dimension/slice/ridge/seed rescue. Engineering dev0 reused, not independent confirmation.',
 hard_cap_jobs=4,official_feedback_for_fit=False,repeat_seed_or_parameter_only=False,benefit_established=False))
candidates=[dict(experiment_id='DREAM_P6_'+('PCA' if arm=='pca' else 'SliceCovariance'),family=p['family'],module='sliced_covariance.py',config=dict(p['config_common'],arm=arm),exact_control='DREAM_P6_PCA',memory_estimate_gib=.64) for arm in p['arms']]
result=freeze(candidates,{'sliced_covariance.py':H/'sliced_covariance.py'},'MODEL_SLICE_COVARIANCE_PAIRED','SLICE_COVARIANCE_ROOT_ENGINEERING_REVIEW.json',worker_name='experiment_worker_v3.py',seed=p['fixed_seed'])
assert len(result['jobs'])==4
put(H/'FORMAL_FREEZE.json',result)
print(json.dumps(dict(analytic_probe_speedup=speed,p7_source_gate='approved',p6_freeze=result)))
