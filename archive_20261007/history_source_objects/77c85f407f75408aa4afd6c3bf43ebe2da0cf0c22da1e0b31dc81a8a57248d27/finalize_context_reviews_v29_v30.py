"""Root interpretation of complete independent trajectory/hash audits, not search reward."""
import numpy as np
from common import ROOT,read,write,sha
registry=read(ROOT/'PHASES_REVIEWED.json')
for name in ('retrieval_origin_v29','axial_origin_v30','grande_origin_v31'):
    phase=ROOT/name;feedback=read(phase/'FEEDBACK_REVIEW.json');curves=read(phase/'REPRESENTATIVE_CURVES_REVIEW.json')
    if not read(phase/'AUDIT_COMPLETED.json')['complete'] or not feedback['all_checks_passed'] or not curves['all_actual_FIT_trajectories_and_tensors_exact']:raise ValueError('Incomplete independent audit')
    if feedback['status']=='complete_root_interpreted_no_promotion':continue
    results=[read(p) for p in sorted((phase/'results').glob('*/RESULT.json'))]
    if len(results)!=feedback['completed_unique_jobs'] or len(read(phase/'reviewed_jobs.json')['reviewed'])!=len(results):raise ValueError('Missing reviewed evidence')
    # Full artifacts were independently rebuilt; root also reads every new curve and full paired metric output.
    summaries=[]
    for row in curves['all_neural_curves']:
        records=row['curves'];first,last=records[0],records[-1]
        if row['method']=='numerical_embedding':continue
        summaries.append(dict(job=row['job'],selected_step=row['steps'],initial_FIT=first['training']['score'],
            complete_FIT=last['training']['score'],complete_inner=last.get('selection',{}).get('score'),
            observed_FIT_peak=max(r['training']['score'] for r in records),
            floor_max=max(r['floor_fraction'] for r in records),complete_actual_parameter_sha256=last['actual_parameter_sha256']))
    outer=read(phase/'OUTER_REVIEW.json');replay=read(phase/'POLICY_REPLAY.json')
    same=[w['static'][-1]['best']==w['learned'][-1]['best'] for w in replay['worlds']]
    if name=='retrieval_origin_v29':
        interpretation=[
            'Shared learned keys and neighbors, value corrections and PC state updates are real; no claim of inactive search.',
            'PC improves its weaker same-init direct comparison, but all independent direct branches remain weaker than actual V28 and strong T2/forest.',
            'Only dev0 Time selects nonzero20; its frozen outer is negative against strong local parent. Dev1/2 inherit actual forest/T2, not new gain.',
            'Time late FIT improves while inner declines; independent direct FIT is also weak, so not every failure can be called only overfitting.',
            'Prior unexplained driver exit remains unknown;22 finished jobs untouched and19 missing blind refits completed, no repeated training.',
            'Do not sweep key width, context size, seed or epochs to rescue this failed recipe.'
        ]
    elif name=='axial_origin_v30':
        interpretation=[
            'Actual per-feature alternating row/field attention, thinking state and PC energy changes were rebuilt exactly; no inactive-mechanism explanation.',
            'Inner-selected frozen winner mean vs actual strong local parent is negative near zero; the positive mean vs weaker T2 does not establish strong-parent gain.',
            'A diagnostic alternating Time role gains on one outer fold, but selecting that role after outer inspection is prohibited. No new candidate selected from it.',
            'Independent direct FIT and inner both remain weak, so not proven simply overfitting or solved by enlarging this same transformer.',
            'Do not sweep thinking-row counts, support sizes, layers, seeds or epochs; change the function class to independently tested hard gradient trees.'
        ]
    else:
        interpretation=[
            'Exact hard forward, declared surrogate gradients, actual selector/threshold/leaf and conditional weight changes were independently rebuilt from FIT.',
            'Learning routes improves weak fixed direct controls, but independent direct FIT and inner remain weaker than strong T2/forest. Not proved solely overfitting.',
            'All12 Time inner choices are0, and blind selected winner mean0 vs actual strong comes entirely from historical inherited models. No new gain.',
            'Leaf-conditioned weights are not a reliable improvement over global weights on these reused folds. Do not rescue with treecount/depth/lr/seed/steps.',
            'Change context representation to source-reviewed induced column attention, CLS row compression and separate ICL/QASSMax, with explicit matched controls.'
        ]
    review=dict(status='root_interpretation_complete_not_promoted',all_actual_artifacts_and_FIT_rebuilds_valid=True,
        reviewed_unique_jobs=len(results),matched_actual_outer_winners=outer['aggregates'],all_outer_diagnostic_role_metrics=outer['rows'],
        all_new_full_curve_summaries=summaries,paired_actual_comparisons=feedback['paired_comparisons'],
        static_learned_terminal_same=same,policy_improvement_proven=False,interpretation=interpretation,
        promotion=False,new_submission_created=False,reused_development_folds=True,noise_floor_calibrated=False,
        original689_used=False,official_score_used=False)
    write(phase/'ROOT_CURVE_INTERPRETATION.json',review)
    feedback.update(status='complete_root_interpreted_no_promotion',promotion_requires_root_interpretation=False,
        root_interpretation_sha256=sha(phase/'ROOT_CURVE_INTERPRETATION.json'),scientific_promotion=False)
    write(phase/'FEEDBACK_REVIEW.json',feedback)
    key=str(phase)
    registry['phases']=[r for r in registry['phases'] if r['phase']!=key]
    registry['phases'].append(dict(phase=key,unique_RESULT_count=len(results),failed=0,
        feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json')))
    print(dict(phase=name,root_reviewed=len(results),winner_mean_vs_strong=outer['aggregates'][0]['mean_delta_vs_actual_previous_winner'],new_candidate=False))
registry['total_actual_unique_jobs']=sum(r['unique_RESULT_count'] for r in registry['phases'])
registry['total_actual_unique_jobs_reviewed']=registry['total_actual_unique_jobs']
write(ROOT/'PHASES_REVIEWED.json',registry)
print(dict(reviewed_total=registry['total_actual_unique_jobs'],includes_controls_and_refits=True,not_independent_algorithms=True))
