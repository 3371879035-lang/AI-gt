"""Close actual hidden-edge evidence after the independent audit."""
from datetime import datetime
from common import ROOT, read, write, sha, alive

p = ROOT / 'hidden_edge_origin_v43'
audit = read(p / 'AUDIT_COMPLETED.json')
evidence = read(p / 'AUDIT_EVIDENCE.json')
if not (audit['passed'] and audit['artifacts'] == 56 and audit['full_trajectory_replays'] == 9 and evidence['passed']):
    raise ValueError('Independent audit incomplete')
if alive(read(p / 'DRIVER.json')['identity']) or alive(read(p / 'AUDIT_DRIVER.json')['identity']):
    raise RuntimeError('Own finite work still active')
records = [read(f) for f in sorted((p / 'results').glob('*/RESULT.json'))]
if len(records) != 56 or list((p / 'results').glob('*/FAILED.json')):
    raise ValueError('Expected56 valid artifacts')
curves = []
for r in records:
    if r['stage'] != 'inner' or r['config']['method'] != 'hidden_edge':
        continue
    rows = read(p / 'results' / r['id'] / 'CURVES.json')
    events = read(p / 'results' / r['id'] / 'STAGES.json')
    curves.append(dict(job=r['id'], mode=r['config']['edge_mode'], selected=r['steps'],
        delta_vs_actual_T2=r['delta_vs_T2'], full_checkpoint_summary=[dict(epoch=c['step'],
            FIT=c['training'], inner=c['selection'], function_delta_RMS=c['mean_expert_delta_RMS'],
            state_norm=c['new_state_norm'], adaptation=c['adaptation']) for c in rows],
        actual_FIT_batch_exposures=len(events), first_gradient=events[0], last_gradient=events[-1]))
if len(curves) != 9 or any(len(c['full_checkpoint_summary']) != 6 for c in curves):
    raise ValueError('Nine new full checkpoint summaries required')
outer = read(p / 'OUTER_REVIEW.json')
pairs = []
for fold in ('dev0', 'dev1', 'dev2'):
    rows = {r['role']: r for r in outer['rows'] if r['fold'] == fold}
    for mode in ('piecewise', 'cubic', 'shared'):
        role = 'E_' + mode
        row = rows[role]
        pairs.append(dict(fold=fold, role=role, selected_epoch=row['steps'], dual_metrics=row['metrics'],
            delta_vs_actual_strong_parent=row['delta_vs_actual_previous_winner'],
            delta_vs_actual_affine_selected_control=row['metrics']['score'] - rows['F_full_delta']['metrics']['score'],
            delta_vs_actual_shared_selected_control=row['metrics']['score'] - rows['E_shared']['metrics']['score'],
            epoch_capacity_and_basis_differences_not_pure_shape_intervention=True))
replay = read(p / 'POLICY_REPLAY.json')
replayed = [dict(fold=w['fold'], static_probes=len(w['static']), learned_probes=len(w['learned']),
    same_terminal_best=w['static'][-1]['best'] == w['learned'][-1]['best']) for w in replay['worlds']]
findings = [
    'Root personally read all30 inner metrics, all9 new complete six-checkpoint inner curves and first/last actual gradient statistics, all30 outer role dual metrics with nine actual new parent pairs, and allthree real replay trees. Independent audit is now complete.',
    'Piecewise selected epochs8/2/0, cubic8/12/0 and shared16/16/0. All dev2 new models fall back to the initial T2 function. Cubic dev1 inner+.000858294580 and shared+.000180134305 over the actual strong inner parent do not transfer to frozen outer.',
    'Frozen strong-parent differences: piecewise[-.006561493153,-.014370771721,0], cubic[-.012357486877,-.029481118874,0], shared[-.004718245521,-.011727737679,0]. Every nonzero new outer correction loses to the actual strong parent. Mean selected-winner change-.009827039625 comes from dev1 cubic loss, with dev0/dev2 inherited parents.',
    'Allnew selected nonzero functions also lose to their actual V41 affine selected continuation in outer. Affine and edge branches have different parameter classes and selected epochs; this is strong negative promotion evidence, not an isolated smoothness/capacity causal estimate.',
    'The independent cubic and piecewise branches each have163072 learned edge coefficients; shared input functions have10192, and compose through the frozen oldW0. The shared class is an explicit restricted edge subspace, not an equal-capacity control.',
    'Full16 FIT scores piecewise97.0222/96.9502/96.9330 while inner96.1165/96.2497/96.2755; cubic97.0008/96.9185/96.9053 while inner96.1260/96.2673/96.2893; shared96.9813/96.8931/96.8866 while inner96.1305/96.2672/96.3115. FIT gains do not establish generalization.',
    'Actual full16 expert function RMS is piecewise .9482/1.0475/.9998, cubic .7193/.7063/.6746 and shared .2567/.2847/.2630. Coefficient gradients and state changes are real with80 actual FIT batch steps per fold, so these negative results are not inactive branches or solver fallback.',
    'FIT projection residuals in float64 are at most2.26e-15 and the float32 forward values are below2e-7. Originals/references remain exactly frozen; latent maps use only ownFIT frozen-expert activations. Raw spline tails clamp but projected basis tails are affine; no globally bounded tail claim.',
    'Nine prospectively fixed complete new inner FIT trajectories, all56 saved states/source/data/prediction/curve hashes and allselected latent maps were independently reconstructed or checked. This is not full trajectory reconstruction of every outer NN.',
    'All26 blind artifacts and six actual V41 affine fullCURVES/STAGES, eighteen actual V12 ordinary inner/outer fullCURVES and six historical forest/actualT2 controls passed before metric truth. Neural FIT parent is in-sample ownFIT, notOOF; forest controls remain actual row-excluded OOF.',
    'Static and learned ten-arm terminal values are equal on allthree folds. No policy improvement, complete KAN/TabPFN/DreamRSI/RRSI or new official96.53 is established. Development folds are reused, original689 is outside exploration and noise-floor is uncalibrated.',
    'Reject promotion and knot/degree/width/lr/seed/epoch rescue sweeps. A different FIT function-risk mechanism may test sensitivity of the learned correction, with an actual ordinary-risk control. Sensitivity has not yet been measured or proved responsible for these failures.'
]
interpretation = dict(status='root_complete_after_independent_audit', unique_jobs=56, inner_jobs=30,
    blind_refits=26, failed=0, all_selected_states_saved_inference_and_metrics_audited=True,
    nine_pretraining_fixed_complete_FIT_replays_exact=True, not_all_NN_trajectories_rebuilt=True,
    all30_inner_metrics_read=True, all9_new_full_curves_read=True, inner_curves=curves,
    all30_outer_roles_read=True, all_new_outer_dual_metrics_and_actual_pairs_read=pairs,
    winner=outer['aggregates'], actual_replay=replayed, causal_findings=findings,
    scientific_promotion=False, new_submission_created=False, development_folds_reused=True,
    original689_not_exploration_reward=True, noise_floor_calibrated=False,
    official_score_used=False, private_labels_states_not_copied=True)
write(p / 'ROOT_CURVE_INTERPRETATION.json', interpretation)
write(p / 'FEEDBACK_REVIEW.json', dict(**interpretation, independent_artifact_evidence=evidence['evidence']))
write(p / 'reviewed_jobs.json', dict(reviewed=[dict(job=r['job'], result_sha256=r['result_sha256'])
    for r in evidence['evidence']], complete_source_bound_root_review=True,
    root_interpretation_sha256=sha(p / 'ROOT_CURVE_INTERPRETATION.json')))
registry = read(ROOT / 'PHASES_REVIEWED.json')
if any(row['phase'] == str(p) for row in registry['phases']):
    raise FileExistsError('Do not recount phase')
registry['phases'].append(dict(phase=str(p), unique_RESULT_count=56, failed=0,
    feedback_review_sha256=sha(p / 'FEEDBACK_REVIEW.json'), reviewed_jobs_sha256=sha(p / 'reviewed_jobs.json')))
registry['total_actual_unique_jobs'] = sum(row['unique_RESULT_count'] for row in registry['phases'])
registry['total_actual_unique_jobs_reviewed'] = registry['total_actual_unique_jobs']
if registry['total_actual_unique_jobs'] != 2545:
    raise ValueError('Unique-job accounting differs')
write(ROOT / 'PHASES_REVIEWED.json', registry)
write(ROOT / 'CURRENT_PHASE.json', dict(phase=p.name,
    status='finite_phase_complete_root_reviewed_pending_new_mechanism',
    driver_identity=read(p / 'DRIVER.json')['identity'], driver_alive=False,
    source_sha256=read(p / 'SESSION.json')['sources']['edge_model.py'],
    inner_completed=30, blind_completed=26, failures=0, root_reviewed_unique_jobs=2545,
    audit_completed=True, audit_failed=False, audit_identity=read(p / 'AUDIT_DRIVER.json')['identity'],
    audit_identity_written_before_work=True, root_interpretation_sha256=sha(p / 'ROOT_CURVE_INTERPRETATION.json'),
    latest_proposal='CORRECTION_JACOBIAN_RISK_PROPOSAL.json', running_own_workers=0,
    checked_at=datetime.now().astimezone().isoformat(), no_new_submission=True))
proposal = read(ROOT / 'HIDDEN_EDGE_FUNCTION_ORIGIN_PROPOSAL.json')
proposal.update(status='finite_complete_independently_audited_root_reviewed_not_promoted', trained=True,
    full_model_implemented=True, independently_frozen=True, actual_FIT_training_started=True,
    inner_jobs=30, unique_blind_refits=26, audit_passed=True,
    shared_input_function_control_added_before_training=True,
    prospective_full_trajectory_audit='Allnine new inner trajectories: three mechanisms times three folds, declared before training',
    root_interpretation_sha256=sha(p / 'ROOT_CURVE_INTERPRETATION.json'))
write(ROOT / 'HIDDEN_EDGE_FUNCTION_ORIGIN_PROPOSAL.json', proposal)
print(dict(root_reviewed=56, total_actual_unique_jobs=2545, new_strong_parent_gain=False))
