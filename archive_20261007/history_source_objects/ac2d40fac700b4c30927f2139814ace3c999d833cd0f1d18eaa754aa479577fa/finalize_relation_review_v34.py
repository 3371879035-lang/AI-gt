"""Root interpretation after the actual independent V34 audit has completed."""
from common import ROOT, read, write, sha

phase = ROOT / 'relation_origin_v34'
f = read(phase/'FEEDBACK_REVIEW.json')
c = read(phase/'REPRESENTATIVE_CURVES_REVIEW.json')
assert read(phase/'AUDIT_COMPLETED.json')['complete']
assert f['all_checks_passed'] and c['all_actual_FIT_trajectories_and_tensors_exact']
assert f['completed_unique_jobs'] == 110 == len(read(phase/'reviewed_jobs.json')['reviewed'])
for e in f['evidence']:
    assert e['source_data_model_prediction_hashes_valid'] and e['saved_inference_exact']
    assert sha(phase/'results'/e['id']/'RESULT.json') == e['result_sha256']
o = read(phase/'OUTER_REVIEW.json')
summaries = []
for r in c['all_neural_curves']:
    if r['method'] != 'relation_graph':
        continue
    z = r['curves'][-1]
    summaries.append(dict(job=r['job'], stage=r['stage'], selected=r['steps'],
        FIT_inner_checkpoints=[dict(step=a['step'],FIT=a['training'],
            inner=a.get('selection')) for a in r['curves']],
        final_topology_movement=z['topology_RMS_movement'],
        final_relation_movement=z['relation_RMS_movement'],
        edge_changes=z['graph_edge_changes'],backoff=z['backoff_fraction'],
        closed_mass=z['closed_edge_mass_max'],floor=max(a['floor_fraction'] for a in r['curves']),
        energy_before=z['energy_before'],energy_after=z['energy_after'],
        PC_movement=z['PC_movement']))
assert len(summaries) == 72
review = dict(status='root_interpretation_complete_not_promoted',reviewed_unique_jobs=110,
    all_artifacts_and_actual_FIT_trajectories_valid=True,new_curve_summaries=summaries,
    actual_paired_comparisons=f['paired_comparisons'],actual_outer_rows=o['rows'],
    frozen_winner_aggregates=o['aggregates'],actual_policy_replay=f['policy_replay'],
    interpretation=[
        'Frozen winner versus actual stronger local ancestors is [-0.0004616521005,0,-0.0018792309663], mean -0.0007802943556. Positive +0.0008379358863 versus weaker T2 is not stronger-parent gain.',
        'Learned topology versus the same-initialized frozen graph improves completed independent-direct inner by +0.238897/+0.196811/+0.509271. Sample-dependent relations also improve those weak direct controls, but all direct outer roles remain below strong T2/forest.',
        'Time late FIT rises to roughly 97.0-97.4 while completed inner stays roughly 95.6-95.9. Dev0 learned-graph early positive own-inner did not transfer: frozen outer -0.02133389857 versus strong. Dev2 readout early inner gain +0.01238273585 became outer -0.0018792309663.',
        'Numeric/topology/relation tensors and actual learned edges change; PC changes the state and reduces its reconstruction energy. Saved inference, complete FIT trajectories/events and historical controls reconstruct exactly. No inactive-implementation explanation.',
        'PC Time all selected step zero. No outer graph/step/mix reselection. No candidate, no parameter/seed/width/depth rescue of this failed recipe.',
        'All three static and learned replay terminal best values are equal at 19 probes. No proven policy uplift or calibrated noise floor.',
        'The distinct whole-support V35 failure has already motivated role-isolated Transformer source and head estimation V36. These are finite adaptations, not full TabPFN or arbitrary-source autonomous research.'
    ],scientific_promotion=False,new_submission_created=False,development_folds_reused=True,
    official_scores_used=False,original689_used=False,noise_floor_calibrated=False)
write(phase/'ROOT_CURVE_INTERPRETATION.json',review)
f.update(status='complete_root_interpreted_no_promotion',promotion_requires_root_interpretation=False,
    root_interpretation_sha256=sha(phase/'ROOT_CURVE_INTERPRETATION.json'))
write(phase/'FEEDBACK_REVIEW.json',f)
reg=read(ROOT/'PHASES_REVIEWED.json')
reg['phases']=[r for r in reg['phases'] if r['phase']!=str(phase)]
reg['phases'].append(dict(phase=str(phase),unique_RESULT_count=110,failed=0,
    feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
    reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json')))
reg['total_actual_unique_jobs']=sum(r['unique_RESULT_count'] for r in reg['phases'])
reg['total_actual_unique_jobs_reviewed']=reg['total_actual_unique_jobs']
write(ROOT/'PHASES_REVIEWED.json',reg)
print(dict(root_reviewed=110,total_reviewed=reg['total_actual_unique_jobs_reviewed'],promoted=False))
