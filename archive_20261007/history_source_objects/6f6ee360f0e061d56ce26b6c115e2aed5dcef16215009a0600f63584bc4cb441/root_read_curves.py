"""Root reads every completed checkpoint and compact cumulative training curves.

No optimizer, model forward, truth-file read, or candidate change.
Independent artifact audit is a separate receipt, required before closure.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, statistics

ROOT = Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
state = read(ROOT/'STATE.json')
done = read(ROOT/'COMPLETED.json')
assert state['completed_segments'] == done['completed_segments'] == 40
points = {}
for f in sorted((ROOT/'results').glob('*/RESULT.json')):
    r = read(f); m = read(f.parent/'INNER_METRIC.json')
    assert m['worker_RESULT_sha256'] == sha(f)
    key = r['config']['id']+'_'+r['fold']
    strongest = m['strongest_registered_own_inner_control']
    points.setdefault(key, []).append(dict(
        step=r['additional_MAE_steps'], base_RNC_step=r['base_RNC_step'],
        RESULT_sha256=sha(f), metric_sha256=sha(f.parent/'INNER_METRIC.json'),
        FIT_metrics=r['latest_fit_metrics'], owninner_metrics=m['metrics'],
        actual_strong_kind=strongest['kind'],
        actual_strong_delta=strongest['candidate_combined_delta'],
        all_actual_controls=[dict(kind=c['kind'],score=c['metrics']['score'],
            delta=c['candidate_combined_delta'],SOURCE_sha256=c['actual_source_RESULT_sha256'],
            prediction_sha256=c['actual_same_fold_prediction_sha256']) for c in m['matched_actual_controls']]))
assert sum(map(len, points.values())) == 40
chains = []
for name, row in state['jobs'].items():
    ps = sorted(points[name], key=lambda x:x['step'])
    out = ROOT/'results'/(name+'__to'+str(row['completed_steps']))
    curves = read(out/'CURVES.json'); stages = read(out/'STAGES.json')
    assert len(stages) == row['completed_steps']
    assert [c['step'] for c in curves] == [p['step'] for p in ps]
    assert all(s['FIT_only'] and s['support_query_IDs_disjoint'] and not s['support_gradient_stopped'] for s in stages)
    fields = ['FIT_risk','gradient_norm','query_key_gradient_norm','support_key_gradient_norm',
              'effective_support','maximum_weight','weight_mass_max_error','key_RMS']
    event_stats = {k:dict(min=min(s[k] for s in stages),max=max(s[k] for s in stages),
                         mean=statistics.fmean(s[k] for s in stages)) for k in fields}
    compact_curves = [dict(step=c['step'],FIT_metrics=c['training'],
        episode_MAE=c['FIT_episode_MAE'],inference_effective_support=c['inference_effective_support'],
        training_effective_support=c['effective_support'],key_RMS=c['key_RMS'],
        parameter_sha256=c['actual_parameter_sha256'],AdamW_steps=c['actual_AdamW_steps'],
        rng_sha256=c['rng_tree_sha256']) for c in curves]
    best = next(p for p in ps if p['step']==row['best_steps'])
    chains.append(dict(chain=name,points=ps,curves=compact_curves,event_summary=event_stats,
        actual_updates=len(stages),selected_step=row['best_steps'],selected_actual_strong_delta=best['actual_strong_delta'],
        selected_vs_existing_RNC=best['owninner_metrics']['score']-ps[0]['owninner_metrics']['score'],
        selected_vs_final=best['owninner_metrics']['score']-ps[-1]['owninner_metrics']['score'],
        stopping_decision=row['last_decision'],CURVES_sha256=sha(out/'CURVES.json'),STAGES_sha256=sha(out/'STAGES.json')))
pairs=[]
for fold in ['dev0','dev1','dev2']:
    sample={p['step']:p for p in points['W_sampled96_'+fold]}
    full={p['step']:p for p in points['W_all_fit_minus_Q32_'+fold]}
    for step in sorted(sample.keys()&full.keys()):
        pairs.append(dict(fold=fold,additional_step=step,
            full_minus_sample_inner=full[step]['owninner_metrics']['score']-sample[step]['owninner_metrics']['score'],
            full_minus_sample_FIT=full[step]['FIT_metrics']['score']-sample[step]['FIT_metrics']['score'],
            equal_updates_not_equal_FLOPs_or_exposure=True))
selected_deltas=[c['selected_actual_strong_delta'] for c in chains]
record=dict(schema='root_warm_support_complete_curve_read_v1',at_utc=datetime.now(timezone.utc).isoformat(),
    completed_checkpoint_points=40,actual_new_MAE_updates=sum(c['actual_updates'] for c in chains),
    chains=chains,same_step_support_pairs=pairs,
    all_40_metrics_all_6_cumulative_curves_and_event_aggregate_read_by_root=True,
    all_selected_points_negative_against_actual_strong=all(d<0 for d in selected_deltas),
    independent_artifact_audit_completed=False,root_scientific_review_completed=False,
    new_candidate_promoted=False,new_ZIP_created=False,outer_refit_authorized=False,
    limits=['Repeated development folds and conditional row bootstrap do not estimate independent training variance.',
        'Five administrative caps and one feedback stop do not prove this architecture is sufficiently trained.',
        'The FIT exclusion diagnostic is not independent because the encoder already learned all FIT targets.',
        'Changing support size did not provide strong-parent gain; this does not prove support mismatch was irrelevant.',
        'The current literal-value kernel adaptation is not full TabPFN or complete DreamRSI/RRSI.',
        'No official score, outer truth, or original689 was used as feedback.'],
    interpretation=['Every branch really changed parameters, optimizer, RNG and functions; both key gradients stayed active.',
        'Selected weak-parent gains are mixed and remain below actual T2/forest/C063 controls.',
        'FIT scores and effective support moved, but their movement did not reliably predict own-inner improvement.',
        'The paired intervention tests risk support roles with equal updates; it does not isolate equal compute.',
        'GPU speed alone is not a demonstrated cure for the transfer/generalization gap.'])
(ROOT/'ROOT_CURVE_READ_0900.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for c in chains:
    print(c['chain'],'points',len(c['points']),'updates',c['actual_updates'],'chosen',c['selected_step'],
          'chosen-parent',round(c['selected_vs_existing_RNC'],9),'chosen-strong',round(c['selected_actual_strong_delta'],9))
    print('curve(step,FITscore,innerscore,inferenceESS)',[(p['step'],round(p['FIT_metrics']['score'],6),round(p['owninner_metrics']['score'],6),round(c['curves'][i]['inference_effective_support'],3)) for i,p in enumerate(c['points'])])
    print('gradient_ranges', {k:[round(v['min'],9),round(v['max'],9)] for k,v in c['event_summary'].items() if 'gradient' in k})
print('same_step_pairs',pairs)
print('actual_new_MAE_updates',record['actual_new_MAE_updates'],'ROOT_CURVE_READ_sha256',sha(ROOT/'ROOT_CURVE_READ_0900.json'))
