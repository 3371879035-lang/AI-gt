"""Close the actual matrix-gradient evidence after its independent audit."""
from datetime import datetime
from common import ROOT, read, write, sha, alive

p = ROOT / 'kronecker_origin_v42'
audit = read(p / 'AUDIT_COMPLETED.json')
evidence = read(p / 'AUDIT_EVIDENCE.json')
if not (audit['passed'] and audit['artifacts'] == 56 and audit['full_trajectory_replays'] == 9 and evidence['passed']):
    raise ValueError('Independent audit incomplete')
if alive(read(p / 'DRIVER.json')['identity']) or alive(read(p / 'AUDIT_DRIVER.json')['identity']):
    raise RuntimeError('Own finite work still active')
records = [read(f) for f in sorted((p / 'results').glob('*/RESULT.json'))]
if len(records) != 56 or list((p / 'results').glob('*/FAILED.json')):
    raise ValueError('Expected 56 valid artifacts')
curves = []
for r in records:
    if r['stage'] != 'inner' or r['config']['method'] != 'kronecker_gradient':
        continue
    rows = read(p / 'results' / r['id'] / 'CURVES.json')
    curves.append(dict(job=r['id'], mode=r['config']['optimizer_mode'], selected=r['steps'],
        delta_vs_actual_T2=r['delta_vs_T2'], full_checkpoint_summary=[dict(epoch=c['step'],
            FIT=c['training'], inner=c['selection'], function_delta_RMS=c['mean_expert_delta_RMS'],
            state_norm=c['new_state_norm'], adaptation=c['adaptation']) for c in rows]))
if len(curves) != 9 or any(len(c['full_checkpoint_summary']) != 6 for c in curves):
    raise ValueError('Nine new full checkpoint summaries required')
outer = read(p / 'OUTER_REVIEW.json')
pairs = []
for fold in ('dev0', 'dev1', 'dev2'):
    rows = {r['role']: r for r in outer['rows'] if r['fold'] == fold}
    for mode in ('diagonal', 'matrix', 'grafted'):
        role = 'K_' + mode
        row = rows[role]
        pairs.append(dict(fold=fold, role=role, selected_epoch=row['steps'], dual_metrics=row['metrics'],
            delta_vs_actual_strong_parent=row['delta_vs_actual_previous_winner'],
            delta_vs_actual_same_parameter_AdamW=row['metrics']['score'] - rows['F_full_delta']['metrics']['score'],
            delta_vs_diagonal=row['metrics']['score'] - rows['K_diagonal']['metrics']['score']))
replay = read(p / 'POLICY_REPLAY.json')
replayed = [dict(fold=w['fold'], static_probes=len(w['static']), learned_probes=len(w['learned']),
    same_terminal_best=w['static'][-1]['best'] == w['learned'][-1]['best']) for w in replay['worlds']]
findings = [
    'Root personally read all 30 inner metrics, all nine new six-checkpoint inner curves and first/last actual gradient statistics, all 30 outer role dual metrics including all nine new matched pairs, and three actual replay trees.',
    'Diagonal and norm-grafted updates selected 0/4/0 epochs; ungrafted matrix updates selected 0/16/0. New dev0/dev2 selected zero epochs, so their outputs are initial T2, not learned improvements.',
    'Strong-parent changes: diagonal [-.00226965581376,-.00415819038147,0], matrix [-.00226965581376,-.00299904526985,0], grafted [-.00226965581376,-.00442864105031,0]. All three winners inherit historical strong parents and have zero new gain.',
    'On dev1 grafted versus diagonal has matched selected epoch4 and inner +.000119886654, but frozen outer -.000270450669. The tiny direction benefit does not transfer. Matrix versus diagonal outer +.001159145112 uses different selected epochs and step norms, so it does not isolate a direction-only benefit.',
    'All updates use the same unrestricted hidden parameter class and lawful same-FIT seven-expert parent. Online off-diagonal moments and function changes are real. Full16 function RMS is diagonal .0736/.1989/.1176, grafted .0975/.2225/.1285, matrix .0118/.0381/.0253.',
    'There are 80 actual FIT batch steps per fold. Spectral-root residuals are at most about3.44e-8; graft norm relative errors are about1e-8. Actual normalized directions rotate. Query does not mutate moments, selected parameter/moment states correspond, and originals/references remain exactly frozen.',
    'The ungrafted matrix norm is substantially smaller, making the norm-grafted comparison necessary. Off-diagonal moment fractions around .881-.894 are not Hessian, Fisher, causal importance or irreducible noise-floor estimates.',
    'FIT gains are tiny; dev1 diagonal/grafted inner peaks at epoch4 then falls. This is valid negative strong-parent evidence, not an inactive optimizer or numerical fallback. Do not rescue this recipe by sweeping epsilon/lr/seed/epochs or adding momentum.',
    'All26 blind hashes, six actual V41 full-delta inner/outer fullCURVES/STAGES and 18 actual V12 ordinary trajectories, forest and T2 controls passed before metric truth. Neural warm FIT parent remains in-sample own-FIT, not OOF.',
    'Static and learned ten-arm terminals are equal on all three folds. No policy uplift, complete TabPFN/DreamRSI/RRSI, new official96.53 or promotable submission is established. Development folds are reused and original689 is not exploration reward.',
    'Next change should enlarge the internal edge-function class from affine matrix corrections to learned nonlinear hidden edge functions, with explicit affine and spline-shape controls. This is a hypothesis, not proof that missing nonlinear edges caused the failures.'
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
if registry['total_actual_unique_jobs'] != 2489:
    raise ValueError('Unique-job accounting differs')
write(ROOT / 'PHASES_REVIEWED.json', registry)
write(ROOT / 'CURRENT_PHASE.json', dict(phase=p.name,
    status='finite_phase_complete_root_reviewed_pending_new_mechanism',
    driver_identity=read(p / 'DRIVER.json')['identity'], driver_alive=False,
    source_sha256=read(p / 'SESSION.json')['sources']['gradient_model.py'],
    inner_completed=30, blind_completed=26, failures=0, root_reviewed_unique_jobs=2489,
    audit_completed=True, audit_failed=False, audit_identity=read(p / 'AUDIT_DRIVER.json')['identity'],
    audit_identity_written_before_work=True, root_interpretation_sha256=sha(p / 'ROOT_CURVE_INTERPRETATION.json'),
    latest_proposal='HIDDEN_EDGE_FUNCTION_ORIGIN_PROPOSAL.json', running_own_workers=0,
    checked_at=datetime.now().astimezone().isoformat(), no_new_submission=True))
proposal = read(ROOT / 'KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json')
proposal.update(status='finite_complete_independently_audited_root_reviewed_not_promoted', trained=True,
    inner_jobs=30, unique_blind_refits=26, audit_passed=True,
    root_interpretation_sha256=sha(p / 'ROOT_CURVE_INTERPRETATION.json'))
write(ROOT / 'KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json', proposal)
print(dict(root_reviewed=56, total_actual_unique_jobs=2489, new_strong_parent_gain=False))
