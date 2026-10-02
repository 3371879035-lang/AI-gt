"""Close root's actual group-risk feedback after the independent audit."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
p=ROOT/'group_risk_origin_v40'
audit=read(p/'AUDIT_COMPLETED.json');evidence=read(p/'AUDIT_EVIDENCE.json')
if not audit['passed'] or audit['artifacts']!=68 or audit['full_trajectory_replays']!=9 or not evidence['passed']:
    raise ValueError('Independent audit incomplete')
if alive(read(p/'DRIVER.json')['identity']) or alive(read(p/'AUDIT_DRIVER.json')['identity']):raise RuntimeError('Own finite work remains active')
records=[read(f) for f in sorted((p/'results').glob('*/RESULT.json'))]
if len(records)!=68 or list((p/'results').glob('*/FAILED.json')):raise ValueError('Expected68 valid artifacts')
curves=[]
for r in records:
    if r['stage']!='inner' or r['config']['method']!='group_risk':continue
    rows=read(p/'results'/r['id']/'CURVES.json')
    curves.append(dict(job=r['id'],kind=r['config']['kind'],risk=r['config']['risk'],selected=r['steps'],
        delta_vs_actual_T2=r['delta_vs_T2'],full_checkpoint_summary=[dict(epoch=c['step'],
            FIT=c['training'],inner=c['selection'],function_delta_RMS=c['mean_expert_delta_RMS'],
            new_state_norm=c['new_state_norm'],FIT_group_risk=c['group_risk']) for c in rows]))
outer=read(p/'OUTER_REVIEW.json');pairs=[]
for fold in ('dev0','dev1','dev2'):
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    for kind,parent in [('continue','N_continue'),('expand','N_field_expand'),('hidden_block','N_hidden_block')]:
        for risk in ('equal','adaptive'):
            role='G_'+kind+'_'+risk;row=rows[role]
            pairs.append(dict(fold=fold,role=role,selected_epoch=row['steps'],dual_metrics=row['metrics'],
                delta_vs_actual_strong_parent=row['delta_vs_actual_previous_winner'],
                delta_vs_matched_ordinary_inner_selected=row['metrics']['score']-rows[parent]['metrics']['score'],
                adaptive_vs_actual_equal=row['metrics']['score']-rows['G_'+kind+'_equal']['metrics']['score']))
replay=read(p/'POLICY_REPLAY.json')
replayed=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),
    same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
finding=[
    'Root read all36 inner metrics, all18 new complete inner checkpoint summaries, all18 new frozen outer dual metrics, actual matched parents and all three real policy replay trees.',
    'All six new dev2 mechanisms selected epoch0. Dev0 mechanisms selected8; dev1 selected4/8/16. Equal-risk continuation is best inner on dev0 and equal-risk expansion on dev1, but neither transfers to the frozen strong outer parent.',
    'Winner strong deltas are -0.0028006507643425493/-0.010819575113515612/0, mean -0.004540075292619387. The third-fold zero is initial-function inheritance, not new learning gain.',
    'Adaptive weights actually move: final maximum probability about0.558 on dev0,0.536 on dev1,0.521 on dev2. Complete FIT function deltas and new block states are nonzero. The protocol and selected-state counters are exact, not an inactive optimizer.',
    'Adaptive versus equal and matched ordinary control has mixed small benefits; every nonzero new outer refit remains worse than the actual strongest local parent. FIT improvements and worst-group reductions are not new generalization evidence.',
    'Same source-exact ordinary histories, lawful same-FIT capsules and full Product-round10 formula were retained. The FIT neural parent is in-sample, not OOF; the historical forest uses actual row-excluded OOF.',
    'Three static/learned replay terminal best values match. Do not claim policy uplift, complete TabPFN, full DreamRSI/RRSI, a noise floor, official96.53 or a new contest ZIP.',
    'Do not rescue this group-risk recipe by changing adversary eta, epochs, seeds, layers or width. The next hypothesis changes which parameter directions can learn, through factorized updates to frozen lawful expert matrices.']
interpretation=dict(status='root_complete_after_independent_audit',unique_jobs=68,inner_jobs=36,blind_refits=32,failed=0,
    all_selected_FIT_group_states_and_full_saved_inference_audited=True,
    nine_pretraining_fixed_complete_FIT_replays_exact=True,not_all_NN_trajectories_rebuilt=True,
    all18_new_curves_read=True,all36_inner_metrics_read=True,inner_curves=curves,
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
registry['phases'].append(dict(phase=str(p),unique_RESULT_count=68,failed=0,
    feedback_review_sha256=sha(p/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(p/'reviewed_jobs.json')))
registry['total_actual_unique_jobs']=sum(row['unique_RESULT_count'] for row in registry['phases'])
registry['total_actual_unique_jobs_reviewed']=registry['total_actual_unique_jobs']
if registry['total_actual_unique_jobs']!=2383:raise ValueError('Actual unique-job accounting differs')
write(ROOT/'PHASES_REVIEWED.json',registry)
write(ROOT/'CURRENT_PHASE.json',dict(phase=p.name,status='finite_phase_complete_root_reviewed_pending_new_mechanism',
    driver_identity=read(p/'DRIVER.json')['identity'],driver_alive=False,
    source_sha256=read(p/'SESSION.json')['sources']['group_model.py'],inner_completed=36,blind_completed=32,
    failures=0,root_reviewed_unique_jobs=2383,audit_completed=True,audit_failed=False,
    audit_identity=read(p/'AUDIT_DRIVER.json')['identity'],audit_identity_written_before_work=True,
    root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'),
    latest_proposal='FACTOR_ADAPTATION_ORIGIN_PROPOSAL.json',
    next_mechanism_status='primary source and narrow homology reviewed; complete model/tests/freeze/training not implemented',
    running_own_workers=0,checked_at=datetime.now().astimezone().isoformat(),no_new_submission=True))
proposal=read(ROOT/'GROUP_RISK_ORIGIN_PROPOSAL.json')
proposal.update(status='finite_complete_independently_audited_root_reviewed_not_promoted',trained=True,
    inner_jobs=36,unique_blind_refits=32,audit_passed=True,root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'))
write(ROOT/'GROUP_RISK_ORIGIN_PROPOSAL.json',proposal)
print(dict(root_reviewed=68,total_actual_unique_jobs=2383,strong_winner_deltas=outer['aggregates'][0]['fold_deltas_vs_actual_previous_winner']))
