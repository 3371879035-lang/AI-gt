"""Close completed V44 evidence once, without opening another training phase."""
from datetime import datetime
from common import ROOT, read, write, sha, alive

p = ROOT/'correction_risk_origin_v44'
registry = read(ROOT/'PHASES_REVIEWED.json')
if any(row['phase'] == str(p) for row in registry['phases']):
    raise FileExistsError('Phase already registered; do not recount')
audit = read(p/'AUDIT_COMPLETED.json')
evidence = read(p/'AUDIT_EVIDENCE.json')
session = read(p/'SESSION.json')
assert audit['passed'] and evidence['passed']
assert audit['artifacts'] == 74 and audit['full_trajectory_replays'] == 9
assert len(evidence['evidence']) == 74
assert audit['audit_source_sha256'] == session['audit_source_sha256'] == sha(ROOT/'audit_correction_jacobian_v44.py')
assert not alive(read(p/'DRIVER.json')['identity']) and not alive(read(p/'AUDIT_DRIVER.json')['identity'])
assert read(p/'PRE_METRIC_GATE.json')['passed']
records = [read(f) for f in sorted((p/'results').glob('*/RESULT.json'))]
assert len(records) == 74 and not list((p/'results').glob('*/FAILED.json'))
assert sum(x['stage']=='inner' for x in records)==39
assert sum(x['stage']=='outer' for x in records)==35
curves = []
for result in records:
    if result['stage']!='inner' or result['config']['method']!='correction_risk':
        continue
    checkpoints = read(p/'results'/result['id']/'CURVES.json')
    stages = read(p/'results'/result['id']/'STAGES.json')
    curves.append(dict(job=result['id'], parameter_class=result['config']['parameter_class'],
        selected_epoch=result['steps'], delta_vs_actual_T2=result['delta_vs_T2'],
        checkpoints=[dict(epoch=x['step'], FIT=x['training'], inner=x['selection'],
            function_delta_RMS=x['mean_expert_delta_RMS'], state_norm=x['new_state_norm'],
            correction_Jacobian=x['FIT_correction_Jacobian']) for x in checkpoints],
        FIT_batch_steps=len(stages), first_gradient=stages[0], last_gradient=stages[-1]))
assert len(curves)==9 and all(len(x['checkpoints'])==6 and x['FIT_batch_steps']==80 for x in curves)
outer = read(p/'OUTER_REVIEW.json')
pairs = []
for fold in ('dev0','dev1','dev2'):
    rows={x['role']:x for x in outer['rows'] if x['fold']==fold}
    for role,parent in [('J_affine','F_full_delta'),('J_cubic','E_cubic'),('J_shared','E_shared')]:
        child=rows[role]; control=rows[parent]
        pairs.append(dict(fold=fold, role=role, ordinary_parent=parent, selected_epoch=child['steps'],
            dual_metrics=child['metrics'], delta_vs_actual_strong=child['delta_vs_actual_previous_winner'],
            delta_vs_selected_ordinary=child['metrics']['score']-control['metrics']['score'],
            different_selected_epochs_not_pure_checkpoint_control=child['steps']!=control['steps']))
replay=read(p/'POLICY_REPLAY.json')
replayed=[dict(fold=x['fold'],same_terminal=x['static'][-1]['best']==x['learned'][-1]['best'],
    static_probes=len(x['static']),learned_probes=len(x['learned'])) for x in replay['worlds']]
findings=[
    'All74 source/data/model/prediction/curve/stage artifacts, selected coordinates/maps/frozen originals, saved inference and dual metrics passed independent audit; nine prospectively fixed new inner complete FIT trajectories replay exactly. Not all outer NN trajectories were rebuilt.',
    'All39 inner metrics, nine six-checkpoint curves with first/last actual gradient statistics, all39 outer role metrics and nine matched ordinary-parent pairs were read. All35 unique blind artifacts and actual V41/V43/V12/forest/T2 controls passed before metric truth.',
    'Jacobian risk improves selected ordinary affine/cubic/shared outer controls on dev0 and dev1, but all nonzero J corrections still lose to actual strong parents. This is a matched recipe diagnostic, not proof of a pure equal-epoch causal effect.',
    'J_affine strong[-.000317302735,-.006004673758,0], J_cubic[-.008625677070,-.021031779451,0], J_shared[-.003496609969,-.010035696140,0]. All dev2 J choices are epoch0, inherited T2, not new gains.',
    'Frozen inner winner strong[-.008625677070,-.029481118874,0], mean-.012702265315; dev1 winner is inherited ordinary cubic. Do not promote or create a new submission from this phase.',
    'FIT/inner gap, nonzero state/function changes and real double-backward penalty gradients remain. Initial function is exact; initial derivative energy has documented FP32 near-zero tolerance1e-14. Reference input graph stays active while reference/base parameters stay frozen.',
    'The 21-scaled numerical coordinate risk excludes categorical spout and rounded parent; extra label-free FIT forward/backward costs mean matched updates are not equal computational cost. No global Lipschitz or physical derivative guarantee is established.',
    'Finite13-arm static/learned replay terminal results agree. Replay is diagnostic, not policy-reward selection; fixed two feedback waves and uncalibrated noise floor are implementation gaps documented in RSI_ORCHESTRATION_CORRECTION_PROPOSAL.',
    'Development folds are reused; original689 and official leaderboard scores were not search rewards. Neural FIT warm parent is ownFIT in-sample, not OOF; forest teacher controls are lawful row-excluded OOF.',
    'The separate V32 training-budget diagnostic finds all15 cold direct models still increasing in FIT and inner score in the final160-to320 interval. Negative320-step metrics are valid but do not justify rejecting that whole family as sufficiently trained. CPU/GPU speedup was not measured.',
    'No new exploration after21:00. Finish delivery of existing complete artifacts; do not sweep lambda/grid/seed/epoch to rescue V44 or silently extend the task overnight.'
]
interpretation=dict(status='root_complete_after_independent_audit_not_promoted',unique_jobs=74,
    inner_jobs=39,unique_blind_refits=35,failed=0,
    audit_source_bound=True,nine_prospective_inner_complete_trajectories_exact=True,
    not_all_NN_trajectories_rebuilt=True,all_inner_metrics_read=True,
    all_new_inner_complete_checkpoint_curves=curves,
    all_outer_roles=outer['rows'],actual_ordinary_parent_pairs=pairs,
    winner=outer['aggregates'],actual_policy_replay=replayed,causal_findings=findings,
    scientific_promotion=False,new_submission_created=False,official_score_used=False,
    original689_not_exploration_reward=True,development_folds_reused=True,noise_floor_calibrated=False)
write(p/'ROOT_CURVE_INTERPRETATION.json',interpretation)
write(p/'FEEDBACK_REVIEW.json',dict(**interpretation,independent_artifact_evidence=evidence['evidence']))
write(p/'reviewed_jobs.json',dict(reviewed=[dict(job=x['job'],result_sha256=x['result_sha256'])
    for x in evidence['evidence']],complete_source_bound_root_review=True,
    root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json')))
registry['phases'].append(dict(phase=str(p),unique_RESULT_count=74,failed=0,
    feedback_review_sha256=sha(p/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(p/'reviewed_jobs.json')))
total=sum(x['unique_RESULT_count'] for x in registry['phases'])
assert total==2619
registry['total_actual_unique_jobs']=registry['total_actual_unique_jobs_reviewed']=total
write(ROOT/'PHASES_REVIEWED.json',registry)
state=read(ROOT/'CURRENT_PHASE.json')
state.update(status='finite_research_complete_delivery_preparation',driver_alive=False,
    audit_completed=True,audit_failed=False,root_current_phase_review_complete=True,
    full_root_review_pending_independent_audit=False,root_reviewed_unique_jobs=total,
    root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'),
    latest_proposal='RSI_ORCHESTRATION_CORRECTION_PROPOSAL.json',
    checked_at=datetime.now().astimezone().isoformat(),new_training_started=False)
write(ROOT/'CURRENT_PHASE.json',state)
proposal=read(ROOT/'CORRECTION_JACOBIAN_RISK_PROPOSAL.json')
proposal.update(status='finite_complete_independently_audited_root_reviewed_not_promoted',
    audit_passed=True,root_review_complete=True,scientific_promotion=False,
    root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'))
write(ROOT/'CORRECTION_JACOBIAN_RISK_PROPOSAL.json',proposal)
for x in curves:
    print(x['job'], 'selected',x['selected_epoch'], 'checkpoints',
        [(c['epoch'],round(c['FIT']['score'],6),round(c['inner']['score'],6),round(c['function_delta_RMS'],6)) for c in x['checkpoints']])
print(dict(root_reviewed=74,total_actual_unique_jobs=total,new_candidate=False))
