"""Root interpretation of the completed independent V32 audit."""
from common import ROOT, read, write, sha

phase = ROOT / 'column_origin_v32'
feedback = read(phase / 'FEEDBACK_REVIEW.json')
curves = read(phase / 'REPRESENTATIVE_CURVES_REVIEW.json')
assert read(phase / 'AUDIT_COMPLETED.json')['complete']
assert feedback['all_checks_passed'] and curves['all_actual_FIT_trajectories_and_tensors_exact']
results = [read(p) for p in sorted((phase / 'results').glob('*/RESULT.json'))]
assert len(results) == feedback['completed_unique_jobs'] == 86
assert len(read(phase / 'reviewed_jobs.json')['reviewed']) == 86
for e in feedback['evidence']:
    assert e['source_data_model_prediction_hashes_valid'] and e['saved_inference_exact']
    assert sha(phase / 'results' / e['id'] / 'RESULT.json') == e['result_sha256']
outer = read(phase / 'OUTER_REVIEW.json')
replay = read(phase / 'POLICY_REPLAY.json')
summaries = []
for row in curves['all_neural_curves']:
    if row['method'] != 'column_compression':
        continue
    first, last = row['curves'][0], row['curves'][-1]
    summaries.append(dict(job=row['job'],selected=row['steps'],initial_FIT=first['training']['score'],
        completed_FIT=last['training']['score'],completed_inner=last.get('selection',{}).get('score'),
        max_floor=max(c['floor_fraction'] for c in row['curves']),final_PC_movement=last['PC_movement'],
        final_energy_before=last['energy_before'],final_energy_after=last['energy_after'],
        column_gradient_sum=row['column_gradient_norm_sum'],inducing_gradient_sum=row['inducing_gradient_norm_sum'],
        query_scaling_gradient_sum=row['query_scaling_gradient_norm_sum']))
review = dict(status='root_interpretation_complete_not_promoted',reviewed_unique_jobs=86,
    actual_all_artifacts_and_FIT_rebuilds_valid=True,all_new_curve_summaries=summaries,
    actual_paired_comparisons=feedback['paired_comparisons'],actual_outer_metrics=outer['rows'],
    actual_frozen_winner=outer['aggregates'],policy_replay=feedback['policy_replay'],
    interpretation=[
        'Inner-frozen winner strong-parent outer deltas +0.00197195/0/-0.00623556, mean -0.00142120424. Positive +0.000197 versus weaker T2 is not strong gain.',
        'Induced-column structure improves weak row-only independent direct controls in all three completed inner comparisons; length/QASSMax/PC effects are mixed and do not transfer to strong parent.',
        'Independent direct FIT and inner are both markedly below strong T2/forest; not proven only overfitting or solved by extending the same capacity.',
        'All complete FIT trajectories, final tensors, legal memory IDs/targets, row exclusions and frozen inference were independently rebuilt exactly; gradients and PC energy really change. No invalid-training explanation.',
        'Query scaling-PC dev0 small signal is not consistent across folds. No outer role/mix reselection, no new submission, no parameter/seed/step sweep to rescue V32.',
        'Source-reviewed AMFormer arithmetic attention V33 is already independently frozen and training; leave source untouched while monitoring its own inner-frozen blind refits.',
        'Static and learned replay terminal outcomes are equal in all related views; no proven policy uplift or calibrated noise floor.'
    ],scientific_promotion=False,new_submission_created=False,original689_used=False,
    official_score_used=False,development_folds_reused=True,noise_floor_calibrated=False)
write(phase / 'ROOT_CURVE_INTERPRETATION.json', review)
feedback.update(status='complete_root_interpreted_no_promotion',promotion_requires_root_interpretation=False,
    root_interpretation_sha256=sha(phase / 'ROOT_CURVE_INTERPRETATION.json'))
write(phase / 'FEEDBACK_REVIEW.json', feedback)
registry = read(ROOT / 'PHASES_REVIEWED.json')
key = str(phase)
registry['phases'] = [r for r in registry['phases'] if r['phase'] != key]
registry['phases'].append(dict(phase=key,unique_RESULT_count=86,failed=0,
    feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json')))
registry['total_actual_unique_jobs'] = sum(r['unique_RESULT_count'] for r in registry['phases'])
registry['total_actual_unique_jobs_reviewed'] = registry['total_actual_unique_jobs']
write(ROOT / 'PHASES_REVIEWED.json', registry)
print(dict(phase='column_origin_v32',root_reviewed=86,total_reviewed=registry['total_actual_unique_jobs_reviewed'],new_candidate=False))
