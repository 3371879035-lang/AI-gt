"""Reviewable proposed configurations, not a freeze, controller or queue."""
import hashlib,json,pathlib
HERE=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def bind(p):return dict(path=str(p),sha256=sha(p))
history=read(HERE/'HISTORY_COVERAGE.json');tests=read(HERE/'MECHANISM_TEST_REPORT.json');smoke=read(HERE/'LIVE_TRAINING_SMOKE.json')
assert tests['status']==smoke['status']=='PASS'
for name,h in tests['source_files'].items():assert sha(HERE/name)==h
for name,h in smoke['source_files'].items():assert sha(HERE/name)==h
family='independent_dataaware_parametric_physical_median_mlp'
candidates=[dict(experiment_id='DATA_A0_NeutralComplete',module='dataaware_median_mlp.py',
 family=family,config=dict(initialization='neutral',max_epochs=256),exact_control=None,requires_warm_experts=False,
 estimated_seconds=180,estimated_memory_GB=1.4,CPU_threads=1),
 dict(experiment_id='DATA_A1_DataAwareComplete',module='dataaware_median_mlp.py',
 family=family,config=dict(initialization='dataaware',max_epochs=256),exact_control='DATA_A0_NeutralComplete',requires_warm_experts=False,
 estimated_seconds=180,estimated_memory_GB=1.4,CPU_threads=1)]
controls=[]
for record in smoke['records']:
    for key in ['job','result','curves','model','independent_cold_load']:
        assert sha(pathlib.Path(record[key]['path']))==record[key]['sha256']
    controls.append(dict(job_id=read(pathlib.Path(record['job']['path']))['job_id'],target_epochs=record['target_epochs'],
       mechanism_activity=record['mechanism_activity'],cold_verified_rows=689))
report=dict(status='SOURCE_READY_MECHANISM_TESTED_ACTUAL_BOUNDED_WORKER_COLD_VERIFIED_PENDING_ROOT_REVIEW',
 source_directory=str(HERE),module='dataaware_median_mlp.py',source_files=smoke['source_files'],
 engineering_source_hash=smoke['source_hash'],module_sha256=sha(HERE/'dataaware_median_mlp.py'),
 dependencies=['numpy','torch; existing runtime only'],history=bind(HERE/'HISTORY_COVERAGE.json'),tests=bind(HERE/'MECHANISM_TEST_REPORT.json'),
 actual_worker_smoke=bind(HERE/'LIVE_TRAINING_SMOKE.json'),audit_scripts=[bind(HERE/p) for p in ['audit_history.py','test_dataaware_median_mlp.py','run_bounded_smoke.py','cold_load_probe.py','package_ready.py']],
 proposed_configs=candidates,
 training_graph='Official X22 -> fit-only robust numeric median/IQR/smooth bound plus nominal spout unknown encoding -> target-specific learned PBLD21x16x3 direct+cosine-linear -> learned input scales -> three NTP256 layers with z+alpha(Mish-z) and scheduled dropout -> NTP scalar -> fit-target median/std physical affine output. Two independent graphs for Iron and Time.',
 init_graph='Only current fit X sets each layer preactivation variance. Standard normal weight columns divided by fit preactivation std (floor1e-4); he+5 bias is negative random convex combination of five fit preactivations. Repeat layerwise, including output. No response label conditions hidden initialization.',
 exact_control='Neutral standard-normal dense weights/biases uses SAME complete architecture/encoder random draws/capacity/trainable scales/alpha, supervised loss, stochastic training clock and regularizers. Only four-layer initialization transform changes. No initialization alpha/encoder or dropout-rate/seed sweep.',
 objective='Each target minimizes unbiased minibatch physical |center+scale*z-y| / current-fit mean(y), exactly the full-fit target WMAPE normalization. Optimizers and checkpoint selection are separate by target, never a combined-score checkpoint.',
 fit_serve_semantics='Training risk uses unclipped physical network outputs; inference clips to current-fit observed target range, as a declared regression output rule. Initialization/preprocessing/target statistics are rebuilt on each stage fit; no query input statistics or labels enter gradients. The range rule makes served absolute loss no larger than unclipped loss on fit targets, but raw-fit descent is not itself served-risk or generalization proof.',
 schedule='Fixed256-epoch four-cycle coslog clock for lr and flat_cos for dropout/decay. Outer selected target epochs stop each independent trajectory without shortening the clock. Full256 selection has no patience stopping between cycles; epoch0 is eligible.',
 source_reference_urls=history['reference_urls'],
 primary_reference_differences=['Physical WMAPE/L1 rather than paper MSE; separate target-native models and internal target-specific checkpoints.',
   'Fit-only numeric missing imputation and nominal one-hot unknown retained; no binary compression or categorical all-channel scaling.',
   'Full available current fit used for initialization, finite std floor; no subsampling or external data.',
   'No official reproduction claim, paper benchmark/meta-trained weights/results, PC, support-label context or residual teacher.'],
 causal_motivation='Old TD-S independent complete-function models memorized fit. This new compound explicitly adds regularization and adaptive per-feature/per-neuron function maps and conditions every layer on fit input geometry; neutral initialization is the exact new-graph control. It does not assert that initializer caused all old failures or that regularization must help.',
 actual_smokes=controls,actual_budget='2epochs+2 target-specific refit or0 per target, dev0 only; four serialized artifacts, four independent cold processes; 27.54s total including process startup',
 full_budget_models_trained=False,full_budget_benefit_unknown=True,not_formally_frozen=True,not_enqueued=True,no_daemon_started=True,
 root_review_before_freeze_required=True,resource_estimate_is_conservative_not_measured_256epoch_peak=True,
 pre_smoke_observed_free_GB=9.27,other_AI_processes_or_files_modified=False,official_scores_used=False,
 residual_candidate=False,full_DreamRSI_RRSI_or_RealMLP_claim=False)
(HERE/'READY_FOR_ROOT_REVIEW.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps(dict(status=report['status'],module_sha256=report['module_sha256'],source_hash=report['engineering_source_hash'],ready_sha256=sha(HERE/'READY_FOR_ROOT_REVIEW.json')),ensure_ascii=False))
