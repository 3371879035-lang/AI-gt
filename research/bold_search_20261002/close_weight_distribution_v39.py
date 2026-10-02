"""Root closes actual feedback after independent engineering replay."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
import numpy as np
p=ROOT/'weight_distribution_origin_v39'
audit=read(p/'AUDIT_COMPLETED.json');evidence=read(p/'AUDIT_EVIDENCE.json')
if not audit['passed'] or audit['artifacts']!=86 or audit['full_trajectory_replays']!=9 or not evidence['passed']:
    raise ValueError('Independent audit incomplete')
if alive(read(p/'DRIVER.json')['identity']):raise RuntimeError('Finite driver still active')
records=[read(f) for f in sorted((p/'results').glob('*/RESULT.json'))]
if len(records)!=86 or list((p/'results').glob('*/FAILED.json')):raise ValueError('Expected complete86 valid artifacts')
curves=[]
for r in records:
    if r['stage']!='inner' or r['config']['method']!='weight_distribution':continue
    rows=read(p/'results'/r['id']/'CURVES.json')
    curves.append(dict(job=r['id'],kind=r['config']['kind'],decoder=r['config']['decoder'],selected=r['steps'],
        delta_vs_actual_T2=r['delta_vs_T2'],
        full_checkpoint_summary=[dict(epoch=c['step'],FIT=c['training'],inner=c['selection'],
            ordinary_endpoint=c['ordinary_endpoint']['selection'],bank_states=c['collected_states'],
            endpoint_displacement_RMS=c['last_state']['endpoint_displacement_RMS'],
            mean_displacement_RMS=c['last_state']['mean_displacement_RMS'],
            variance_mean=c['last_state']['population_variance_mean'],
            floor_fraction=c['prediction_floor_fraction']) for c in rows]))
outer=read(p/'OUTER_REVIEW.json');pairs=[]
for fold in ('dev0','dev1','dev2'):
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    for kind,parent in [('continue','N_continue'),('expand','N_field_expand'),('hidden_block','N_hidden_block')]:
        for decoder in ('parameter_mean','function_mean','gaussian_integral'):
            role='W_'+kind+'_'+decoder;row=rows[role]
            pairs.append(dict(fold=fold,role=role,selected_epoch=row['steps'],
                dual_metrics=row['metrics'],delta_vs_actual_strong_parent=row['delta_vs_actual_previous_winner'],
                delta_vs_matched_ordinary_inner_selected=row['metrics']['score']-rows[parent]['metrics']['score']))
replay=read(p/'POLICY_REPLAY.json')
replayed=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),
    same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
finding=[
    'Root read all27 new inner complete checkpoint summaries, all45 inner metrics, all27 new frozen outer dual metrics, actual parent comparisons and three actual tree replays.',
    'All18 new dev0/dev2 branches selected epoch0; all nine dev1 branches selected2 or16. Dev1 small inner improvements did not beat the frozen actual strong parent on outer.',
    'Dev1 expanded averaging improves compared with matched ordinary selected continuation but remains about -0.0061 against actual stronger forest. A weaker-control benefit is not a promotable gain.',
    'All decoders share the exact ordinary trajectory; selected bank moments and complete seven-network Product-round10 restoration audited. Actual endpoint/mean displacement and variance are nonzero; no inactive mechanism or implementation-failure evidence.',
    'Parameter mean, function mean and antithetic integral have very similar curves in these finite banks. This suggests limited function diversity here, not a proof of exact linearity or a calibrated posterior.',
    'Stage winner versus actual strong parent is zero in all folds by inherited historical controls; no new structure gain, policy uplift, official score or contest ZIP.',
    'The next hypothesis changes FIT group risk rather than rescuing bank window, rank, covariance scale, count, learning rate, seeds or epochs.']
interpretation=dict(status='root_complete_after_independent_audit',unique_jobs=86,inner_jobs=45,blind_refits=41,failed=0,
    all_selected_banks_moments_decodes_audited=True,nine_pretraining_fixed_complete_FIT_replays_exact=True,
    not_all_NN_trajectories_rebuilt=True,all27_new_curves_read=True,inner_curves=curves,
    all_new_outer_dual_metrics_and_actual_pairs_read=pairs,winner=outer['aggregates'],actual_replay=replayed,
    causal_findings=finding,scientific_promotion=False,new_submission_created=False,
    development_folds_reused=True,original689_not_exploration_reward=True,noise_floor_calibrated=False,
    official_score_used=False,private_banks_labels_states_not_copied=True)
write(p/'ROOT_CURVE_INTERPRETATION.json',interpretation)
write(p/'FEEDBACK_REVIEW.json',dict(**interpretation,independent_artifact_evidence=evidence['evidence']))
write(p/'reviewed_jobs.json',dict(reviewed=[dict(job=r['job'],result_sha256=r['result_sha256']) for r in evidence['evidence']],
    complete_source_bound_root_review=True,root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json')))
registry=read(ROOT/'PHASES_REVIEWED.json')
if any(row['phase']==str(p) for row in registry['phases']):raise FileExistsError('Do not recount completed phase')
registry['phases'].append(dict(phase=str(p),unique_RESULT_count=86,failed=0,
    feedback_review_sha256=sha(p/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(p/'reviewed_jobs.json')))
registry['total_actual_unique_jobs']=sum(row['unique_RESULT_count'] for row in registry['phases'])
registry['total_actual_unique_jobs_reviewed']=registry['total_actual_unique_jobs']
if registry['total_actual_unique_jobs']!=2315:raise ValueError('Actual unique-job accounting differs')
write(ROOT/'PHASES_REVIEWED.json',registry)
# The audit exited normally before the delayed external identity read. Preserve
# this metadata omission without inventing a creation time or repeating work.
write(p/'AUDIT_LAUNCH_METADATA_REPAIR.json',dict(status='late_live_identity_read_missed_normal_completed_audit',
    native_hidden_launch_PID_recorded=4260,creation_time_live_identity_not_captured=True,
    audit_source_sha256=audit['audit_source_sha256'],completed_marker_sha256=sha(p/'AUDIT_COMPLETED.json'),
    independent_artifact_checks_unaffected=True,repeated_audits=0,repeated_training=0,
    no_unknown_creation_time_or_cmdline_fabricated=True,
    next_audit_must_write_identity_in_its_own_main_before_work=True))
write(ROOT/'CURRENT_PHASE.json',dict(phase=p.name,status='finite_phase_complete_root_reviewed_pending_new_mechanism',
    driver_identity=read(p/'DRIVER.json')['identity'],driver_alive=False,
    source_sha256=read(p/'SESSION.json')['sources']['distribution_model.py'],
    inner_completed=45,blind_completed=41,failures=0,root_reviewed_unique_jobs=2315,
    audit_completed=True,audit_failed=False,audit_recorded_PID=4260,audit_creation_time_unknown=True,
    root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'),
    latest_proposal='GROUP_RISK_ORIGIN_PROPOSAL.json',
    next_mechanism_status='primary source and FIT-only diagnostic read; complete model/tests/freeze/training not implemented',
    running_own_workers=0,checked_at=datetime.now().astimezone().isoformat(),no_new_submission=True))
print(dict(root_reviewed=86,total_actual_unique_jobs=2315,strong_winner_deltas=outer['aggregates'][0]['fold_deltas_vs_actual_previous_winner']))
