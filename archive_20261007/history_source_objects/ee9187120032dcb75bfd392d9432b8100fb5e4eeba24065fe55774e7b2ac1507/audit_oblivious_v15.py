"""Independently replay all saved inference/metrics, inspect complete curves."""
import importlib
import pickle
import sys
import numpy as np
from common import ROOT, read, write, sha, metric, offline

phase = ROOT/'oblivious_origin_v15'
if not (phase/'REPORT.json').exists():
    raise RuntimeError('Do not inspect outer truth before finite completion')
gate = read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['query_truth_not_opened']:
    raise ValueError('Pre-truth source/control gate required')
session = read(phase/'SESSION.json'); frozen = read(phase/'OUTER_FREEZE.json')
for name, digest in session['sources'].items():
    if sha(phase/'snapshot'/name) != digest: raise ValueError('Frozen source changed')
if sha(phase/'controller.py') != session['controller_sha256']: raise ValueError('Controller changed')
sys.path.insert(0, str(phase/'snapshot'))
importlib.import_module('node_model'); importlib.import_module('honest_model')
offline()
evidence = []; curves_read = []; outer_values = {}
for path in sorted((phase/'results').glob('*/RESULT.json')):
    result = read(path); job = read(phase/'jobs'/(result['id']+'.json')); folder = path.parent
    if result['sources'] != session['sources'] or job['sources'] != session['sources']:
        raise ValueError('Job source mismatch')
    if job['config'] != result['config'] or job['seed'] != session['seed']: raise ValueError('Config/seed differs')
    if sha(job['data']) != result['data_sha256'] or job['data_sha256'] != result['data_sha256']:
        raise ValueError('Data source changed')
    for filename, key in [('prediction.npz', 'prediction_sha256'), ('model.pkl', 'model_sha256')]:
        if sha(folder/filename) != result[key]: raise ValueError('Artifact hash changed')
    data = dict(np.load(job['data'], allow_pickle=False)); pred = dict(np.load(folder/'prediction.npz', allow_pickle=False))
    if not np.array_equal(pred['query_ids'], data['query_ids']) or set(data['fit_ids']) & set(data['query_ids']):
        raise ValueError('FIT/query identity boundary changed')
    model = pickle.loads((folder/'model.pkl').read_bytes())
    if not np.array_equal(model.predict(data['query_x']), pred['prediction']): raise ValueError('Saved inference differs')
    curves = read(folder/'CURVES.json'); chosen = next(c for c in curves if c['step'] == result['steps'])
    actual_fit = metric(data['fit_y'], model.predict(data['fit_x']))
    if any(abs(actual_fit[k]-chosen['training'][k]) > 1e-9 for k in actual_fit): raise ValueError('FIT selected curve mismatch')
    if result['stage'] == 'inner':
        actual = metric(data['selection_y'], pred['prediction'])
        if any(abs(actual[k]-result['metrics'][k]) > 1e-10 or abs(actual[k]-chosen['selection'][k]) > 1e-10 for k in actual):
            raise ValueError('Inner metrics differ')
        if result['config']['method'] == 'oblivious_tables' and chosen['selection']['score'] != max(c['selection']['score'] for c in curves):
            raise ValueError('Epoch not selected by own-inner completed checkpoints')
    else:
        if set(data) != {'fit_x', 'fit_y', 'fit_ids', 'query_x', 'query_ids'}: raise ValueError('Query truth in outer input')
        if not any(c['config'] == result['config'] and c['steps'] == result['steps'] and c['fold'] == result['fold'] for c in frozen['selected']):
            raise ValueError('Unfrozen outer refit')
        ref = ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{result['fold']}.npz"
        if sha(ref) != session['metrics_only_sha256'][result['fold']]: raise ValueError('Metric truth changed')
        truth = dict(np.load(ref, allow_pickle=False))
        if not np.array_equal(truth['ids'], pred['query_ids']): raise ValueError('Metric identity mismatch')
        actual = metric(truth['y'], pred['prediction']); outer_values[result['id']] = actual
    if result['config']['method'] == 't2_control':
        parent = data['parent_prediction'] if result['stage'] == 'inner' else truth['parent']
        if not np.array_equal(pred['prediction'], parent): raise ValueError('Actual T2 control differs')
    if result['config']['method'] == 'oblivious_tables':
        for row in curves:
            for diag in row['diagnostics']:
                if diag['route_probability_sum_max_error'] > 1e-10: raise ValueError('Route mass not normalized')
                if result['config']['routing'] == 'fixed' and not diag['routing_exactly_initial']:
                    raise ValueError('Fixed routing moved')
        if result['config']['origin'] == 'residual':
            if not all(c['original_Iron_exact'] for c in curves): raise ValueError('Residual Iron changed')
            if not np.array_equal(pred['prediction'][:, 0], data['query_x'][:, 22]): raise ValueError('Query Iron changed')
        else:
            changed = data['query_x'].copy(); changed[:, 22:] = np.nan
            if not np.array_equal(model.predict(changed), pred['prediction']): raise ValueError('Direct used parent inputs')
        curves_read.append(dict(id=result['id'], first=curves[0], selected=chosen, last=curves[-1],
                               complete_curves_sha256=sha(folder/'CURVES.json'), private_weights_not_copied=True))
    evidence.append(dict(id=result['id'], stage=result['stage'], fold=result['fold'], steps=result['steps'],
                         source_data_model_prediction_hashes_valid=True, saved_inference_exact=True,
                         selected_FIT_curve_valid=True, recomputed_metrics=actual,
                         result_sha256=sha(path), curves_sha256=sha(folder/'CURVES.json')))
expected_inner = len(session['grammar'])*3
expected_outer = len({f"{r['config']['id']}_{r['fold']}" for r in frozen['selected']})
if len(evidence) != expected_inner+expected_outer: raise ValueError('Half batch is not complete')
outer = read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    if any(abs(outer_values[row['job_id']][k]-row['metrics'][k]) > 1e-10 for k in row['metrics']):
        raise ValueError('Controller metric differs from independent recomputation')
controls = []
for fold in ('dev0', 'dev1', 'dev2'):
    for now, old in [('T_magnitude_time', 'P_magnitude_time'), ('T_magnitude_dual', 'P_magnitude_dual')]:
        a = phase/'results'/f'inner_{now}_{fold}'; b = ROOT/'score_supervision_v6/results'/f'inner_{old}_{fold}'
        pa = dict(np.load(a/'prediction.npz', allow_pickle=False)); pb = dict(np.load(b/'prediction.npz', allow_pickle=False))
        if not np.array_equal(pa['prediction'], pb['prediction']) or not np.array_equal(pa['query_ids'], pb['query_ids']) or read(a/'RESULT.json')['steps'] != read(b/'RESULT.json')['steps']:
            raise ValueError('Historical strong controls differ')
        controls.append(dict(current=a.name, actual_prior=b.name, predictions_IDs_steps_exact=True))
paired = []
for fold in ('dev0', 'dev1', 'dev2'):
    rows = {r['role']: r for r in outer['rows'] if r['fold'] == fold}
    pairs = []
    for fixed, learned in [('O_fixed_direct', 'O_learned_direct'), ('O_fixed_time', 'O_learned_time')]:
        a = read(phase/'results'/f'inner_{fixed}_{fold}'/'CURVES.json')
        b = read(phase/'results'/f'inner_{learned}_{fold}'/'CURVES.json')
        if a[0]['training'] != b[0]['training'] or a[0]['selection'] != b[0]['selection']:
            raise ValueError('Paired initial table functions differ')
        path = []
        for ca, cb in zip(a, b):
            if ca['step'] != cb['step']: raise ValueError('Paired checkpoint budgets differ')
            path.append(dict(step=ca['step'], learned_minus_fixed_FIT=cb['training']['score']-ca['training']['score'],
                             learned_minus_fixed_selection=cb['selection']['score']-ca['selection']['score']))
        pairs.append(dict(fixed=fixed, learned=learned, initial_function_exact=True,
                          learned_minus_fixed_selected_outer=rows[learned]['metrics']['score']-rows[fixed]['metrics']['score'],
                          matched_checkpoint_path=path))
    paired.append(dict(fold=fold, fixed_learned_pairs=pairs,
                       deltas_vs_actual_strong_parent={name: rows[name]['delta_vs_actual_previous_winner']
                             for name in ('O_fixed_direct', 'O_learned_direct', 'O_fixed_time', 'O_learned_time', 'O_hier_direct', 'O_hier_time')},
                       selected_steps={name: rows[name]['steps'] for name in rows}))
replay = read(phase/'POLICY_REPLAY.json')
replayed = [dict(fold=w['fold'], static_probes=len(w['static']), learned_probes=len(w['learned']),
                 same_terminal_best=w['static'][-1]['best'] == w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json', dict(all_new_complete_curves_read=True, rows=curves_read,
      private_model_weights_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json', dict(status='complete_independent_local_review', all_checks_passed=True,
      completed_unique_jobs=len(evidence), inner_jobs=expected_inner, outer_jobs=expected_outer, failed_jobs=0,
      evidence=evidence, actual_historical_controls=controls, paired_comparisons=paired,
      winner_aggregates=outer['aggregates'], policy_replay=replayed, scientific_promotion=False,
      promotion_requires_root_interpretation=True, official_score_used=False, new_submission_created=False,
      reused_development_folds=True, original689_not_exploration_reward=True,
      finite_related_replay_not_proven_policy_uplift=True, noise_floor_calibrated=False))
write(phase/'reviewed_jobs.json', dict(reviewed=[dict(job=r['id'], result_sha256=r['result_sha256']) for r in evidence],
                                     complete_source_bound_review=True))
print(dict(reviewed=len(evidence), paired=paired, winner_aggregates=outer['aggregates']))
