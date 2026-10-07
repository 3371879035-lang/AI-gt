"""Close actual factor-adaptation evidence after the independent audit."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
p=ROOT/'factor_origin_v41'
audit=read(p/'AUDIT_COMPLETED.json');evidence=read(p/'AUDIT_EVIDENCE.json')
if not audit['passed'] or audit['artifacts']!=50 or audit['full_trajectory_replays']!=9 or not evidence['passed']:
    raise ValueError('Independent audit incomplete')
if alive(read(p/'DRIVER.json')['identity']) or alive(read(p/'AUDIT_DRIVER.json')['identity']):raise RuntimeError('Own finite work active')
records=[read(f) for f in sorted((p/'results').glob('*/RESULT.json'))]
if len(records)!=50 or list((p/'results').glob('*/FAILED.json')):raise ValueError('Expected50 valid artifacts')
curves=[]
for r in records:
    if r['stage']!='inner' or r['config']['method']!='factor_adaptation':continue
    rows=read(p/'results'/r['id']/'CURVES.json')
    curves.append(dict(job=r['id'],mode=r['config']['update_mode'],selected=r['steps'],
        delta_vs_actual_T2=r['delta_vs_T2'],full_checkpoint_summary=[dict(epoch=c['step'],
            FIT=c['training'],inner=c['selection'],function_delta_RMS=c['mean_expert_delta_RMS'],
            new_state_norm=c['new_state_norm'],adaptation=c['adaptation']) for c in rows]))
if len(curves)!=9:raise ValueError('Nine new complete checkpoint summaries required')
outer=read(p/'OUTER_REVIEW.json');pairs=[]
for fold in ('dev0','dev1','dev2'):
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    for mode in ('full_delta','fixed_factor','learned_factor'):
        role='F_'+mode;row=rows[role]
        pairs.append(dict(fold=fold,role=role,selected_epoch=row['steps'],dual_metrics=row['metrics'],
            delta_vs_actual_strong_parent=row['delta_vs_actual_previous_winner'],
            delta_vs_actual_ordinary_continue=row['metrics']['score']-rows['N_continue']['metrics']['score'],
            learned_vs_fixed_A=row['metrics']['score']-rows['F_fixed_factor']['metrics']['score']))
replay=read(p/'POLICY_REPLAY.json')
replayed=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),
    same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
finding=[
    'Root personally read all27 inner metrics, all9 new complete inner checkpoint summaries, all27 outer role dual metrics including all9 new paired roles, actual matched parents and all three real replay trees.',
    'All three dev2 update mechanisms selected epoch0. Full hidden delta selected8/16 on dev0/dev1; factors selected2/12. All nonzero new frozen outer refits are worse than the actual strongest local parent.',
    'Full-delta strong changes are -0.0005029456594/-0.0065678671001/0; fixed-factor -0.0012137141666/-0.0042633933405/0; learned-factor -0.0012036350325/-0.0042229487650/0. Every zero is initial T2 inheritance, not a trained improvement.',
    'Restricting updates to hidden matrices improves the weaker ordinary continuation on both nonzero folds, but neither the unrestricted hidden update nor rank2 factors beats the strong T2/forest parent. Learned A versus fixed A has only tiny local differences; it is not a promotion result.',
    'Matrices, A/B gradients and functions truly move. Full hidden update has actual maximum rank16; both factor mechanisms remain rank2. Trainable counts are23296/2912/5824 for full/fixed/learned. Learned A displacement is nonzero and every original matrix/input/bias/head/normalization/reference is exactly frozen.',
    'This is not an inactive optimizer, broken rank constraint or capsule mismatch. FIT/inner trajectories show small oscillations and a wholly negative third fold; do not assert a single proven overfitting explanation.',
    'All18 actual V12 ordinary inner/outer prediction/ID/epoch/fullCURVES and the historical forest/T2 controls were exact before outer truth was read. Neural FIT parents are in-sample own-FIT, not OOF; forest teachers remain actual row-excluded OOF.',
    'Three static/learned9-arm terminal best values match. No policy uplift, noise-floor result, complete TabPFN/DreamRSI or new official96.53/contest ZIP is established.',
    'Do not rescue the failed factor recipe with rank/alpha/lr/seed/epoch sweeps. The next hypothesis changes the gradient metric through full within-matrix correlations, while retaining the unrestricted hidden parameter class and explicit diagonal-control exposure.']
interpretation=dict(status='root_complete_after_independent_audit',unique_jobs=50,inner_jobs=27,blind_refits=23,failed=0,
    all_selected_hidden_factors_frozen_originals_and_saved_inference_audited=True,
    nine_pretraining_fixed_complete_FIT_replays_exact=True,not_all_NN_trajectories_rebuilt=True,
    all9_new_curves_read=True,all27_inner_metrics_read=True,inner_curves=curves,
    all_new_outer_dual_metrics_and_actual_pairs_read=pairs,winner=outer['aggregates'],actual_replay=replayed,
    causal_findings=finding,scientific_promotion=False,new_submission_created=False,
    development_folds_reused=True,original689_not_exploration_reward=True,noise_floor_calibrated=False,
    official_score_used=False,private_labels_states_not_copied=True)
write(p/'ROOT_CURVE_INTERPRETATION.json',interpretation)
write(p/'FEEDBACK_REVIEW.json',dict(**interpretation,independent_artifact_evidence=evidence['evidence']))
write(p/'reviewed_jobs.json',dict(reviewed=[dict(job=r['job'],result_sha256=r['result_sha256']) for r in evidence['evidence']],
    complete_source_bound_root_review=True,root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json')))
registry=read(ROOT/'PHASES_REVIEWED.json')
if any(row['phase']==str(p) for row in registry['phases']):raise FileExistsError('Do not recount phase')
registry['phases'].append(dict(phase=str(p),unique_RESULT_count=50,failed=0,
    feedback_review_sha256=sha(p/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(p/'reviewed_jobs.json')))
registry['total_actual_unique_jobs']=sum(row['unique_RESULT_count'] for row in registry['phases'])
registry['total_actual_unique_jobs_reviewed']=registry['total_actual_unique_jobs']
if registry['total_actual_unique_jobs']!=2433:raise ValueError('Unique-job accounting differs')
write(ROOT/'PHASES_REVIEWED.json',registry)
write(ROOT/'CURRENT_PHASE.json',dict(phase=p.name,status='finite_phase_complete_root_reviewed_pending_new_mechanism',
    driver_identity=read(p/'DRIVER.json')['identity'],driver_alive=False,
    source_sha256=read(p/'SESSION.json')['sources']['factor_model.py'],inner_completed=27,blind_completed=23,
    failures=0,root_reviewed_unique_jobs=2433,audit_completed=True,audit_failed=False,
    audit_identity=read(p/'AUDIT_DRIVER.json')['identity'],audit_identity_written_before_work=True,
    root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'),
    latest_proposal='KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json',
    next_mechanism_status='primary sources and narrow homology reviewed; full model/tests/freeze/training not implemented',
    running_own_workers=0,checked_at=datetime.now().astimezone().isoformat(),no_new_submission=True))
proposal=read(ROOT/'FACTOR_ADAPTATION_ORIGIN_PROPOSAL.json')
proposal.update(status='finite_complete_independently_audited_root_reviewed_not_promoted',trained=True,
    inner_jobs=27,unique_blind_refits=23,audit_passed=True,root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'))
write(ROOT/'FACTOR_ADAPTATION_ORIGIN_PROPOSAL.json',proposal)
print(dict(root_reviewed=50,total_actual_unique_jobs=2433,strong_winner_deltas=outer['aggregates'][0]['fold_deltas_vs_actual_previous_winner']))
