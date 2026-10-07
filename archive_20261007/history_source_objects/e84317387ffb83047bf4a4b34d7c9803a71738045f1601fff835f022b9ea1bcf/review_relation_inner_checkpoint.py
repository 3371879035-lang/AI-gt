"""Review completed source-bound jobs without treating a half phase as complete."""
from datetime import datetime
from common import ROOT,read,write,sha
phase=ROOT/'relation_origin_v34';session=read(phase/'SESSION.json')
results=[read(p) for p in sorted((phase/'results').glob('inner_*/RESULT.json'))]
evidence=[];curves=[]
for r in results:
    out=phase/'results'/r['id'];job=read(phase/'jobs'/(r['id']+'.json'))
    if r['sources']!=session['sources'] or r['config']!=job['config'] or r['data_sha256']!=sha(job['data']):
        raise ValueError('Completed source/data/config binding')
    for n,k in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(out/n)!=r[k]:raise ValueError('Completed artifact changed')
    cs=read(out/'CURVES.json')
    if r['config']['method']=='relation_graph':
        if sha(out/'STAGES.json')!=r['stage_events_sha256']:raise ValueError('Bound update event')
        es=read(out/'STAGES.json');strong=max(a['metrics']['score'] for a in results if a['fold']==r['fold'] and a['config']['method'] in ('t2_control','honest_forest'))
        curves.append(dict(job=r['id'],origin=r['config']['origin'],mechanism=r['config']['mechanism'],
            selected=r['steps'],inner_delta_vs_actual_strong=r['metrics']['score']-strong,
            full_curve_points=[dict(step=c['step'],FIT=c['training']['score'],inner=c['selection']['score'],
                topology_RMS=c['topology_RMS_movement'],relation_RMS=c['relation_RMS_movement'],
                density=c['graph_density'],edge_changes=c['graph_edge_changes'],backoff=c['backoff_fraction'],
                floor=c['floor_fraction'],closed_edge_mass=c['closed_edge_mass_max']) for c in cs],
            actual_gradient_sums={k:sum(e[k] for e in es) for k in ('numeric_gradient_norm','topology_gradient_norm','relation_gradient_norm','readout_gradient_norm')}))
    evidence.append(dict(id=r['id'],result_sha256=sha(out/'RESULT.json'),
        source_bound_artifact_hashes_valid=True,independent_complete_FIT_rebuild=False))
review=dict(status='partial_completed_inner_curve_review_not_promotion',updated=datetime.now().astimezone().isoformat(),
    completed_inner=len(results),all_phase_complete=(phase/'REPORT.json').exists(),curves=curves,
    evidence=evidence,scientific_promotion=False,official_score_used=False,original689_used=False,
    interpretation=['Time readout/frozen initial dev2 completed checkpoints20 are small same-inner signals only; dev0/dev1 choose0. Later FIT improves while inner degrades.',
        'Dedicated readout and fixed topology direct controls remain weak against strongest actual local parent; not a full diagnosis of learned topology branches, which are still training.',
        'Unmasked graph_edge_changes is relative to initial threshold adjacency, hence a nonzero constant is a control graph difference, not learned topology turnover.',
        'Unexpected terminated processes are infrastructure interruption, not model effect failures. Completed jobs preserved; interrupted only resumed.',
        'No outer role/mix adjustment; finite controller uses own-inner feedback. Full independent audit still required.'])
write(phase/'INNER_CHECKPOINT_REVIEW.json',review)
write(phase/'reviewed_jobs.json',dict(reviewed=evidence,scope='partial hash/curve review; full FIT audit pending'))
print({'completed_inner':len(results),'new_curve_summaries':len(curves),
    'summary':[{k:c[k] for k in ('job','selected','inner_delta_vs_actual_strong')} for c in curves]})
