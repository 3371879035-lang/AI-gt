"""Independently reconstruct complete soft banks; never reselect a model."""
import importlib
import pickle
import sys
import numpy as np
from scipy.special import ndtr
from common import ROOT, read, write, sha, metric, offline
phase = ROOT/'shared_origin_v22'
if not (phase/'REPORT.json').exists(): raise RuntimeError('Complete stage required')
gate = read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['query_truth_not_opened'] or not gate['actual_soft_V21_three_full_trajectories_exact']:
    raise ValueError('Pre-truth actual control gate required')
session = read(phase/'SESSION.json'); frozen = read(phase/'OUTER_FREEZE.json')
for name, h in session['sources'].items():
    if sha(phase/'snapshot'/name) != h: raise ValueError('Frozen source changed')
if sha(phase/'controller.py') != session['controller_sha256']: raise ValueError('Controller drift')
sys.path.insert(0, str(phase/'snapshot'))
soft = importlib.import_module('soft_model'); field = importlib.import_module('field_model'); hard = importlib.import_module('posterior_model')
importlib.import_module('honest_model'); offline()
evidence = []; curve_rows = []; outer_values = {}; complete_models = {}; cache = {}


def check_soft_bank(c, x):
    shared = hasattr(c, 'shared')
    state = (c.cuts,c.scales,c.draws,c.sigmas,c.center,c.width)
    if shared: state = state+(c.field_states,)
    if c.bank_sha256 != soft.digest(state): raise ValueError('Actual bank identity')
    if len(c.draws)!=c.settings['retain'] or len(c.sigmas)!=len(c.draws):raise ValueError('Incomplete bank')
    g=(field.FieldGeometry if shared else soft.SoftGeometry)(x[:,:22],c.settings['max_depth'],c.settings['min_leaf'],c.settings['cut_count'])
    if g.cuts!=c.cuts or not np.array_equal(g.scales,c.scales):raise ValueError('FIT cuts/scales')
    sweeps=c.settings['burn']+c.settings['retain']*c.settings['thin']
    if len(c.trajectory)!=sweeps or any(e['partial_sum_max_error']>1e-10 for e in c.trajectory):raise ValueError('Complete valid sweeps')
    if any(e['bandwidth_proposed'] for e in c.trajectory):raise ValueError('Fixed bandwidth moved')
    if shared:
        if len(c.field_states)!=len(c.draws):raise ValueError('Field state bank identity')
        if any(e['field_proposed'] for e in c.trajectory[:c.settings['burn']]):raise ValueError('Shared uniform burn violated')
        if not c.shared and any(e['field_proposed'] for e in c.trajectory):raise ValueError('Uniform field state moved')
        for s in c.field_states:field.probability_state(s,22)
        if not np.array_equal(c.final_field_probabilities,c.field_states[-1]):raise ValueError('Final actual field state')
    if any(not np.isfinite(s) or s<=0 for s in c.sigmas):raise ValueError('Positive variance')
    for k,(trees,values,taus) in enumerate(c.draws):
        if len(trees)!=c.settings['trees'] or len(values)!=len(trees) or len(taus)!=len(trees):raise ValueError('Tree bank count')
        for tree,value,tau in zip(trees,values,taus):
            st=g.states(tree)
            if {p for p,(t,_,_) in st.items() if t is None}!=set(value):raise ValueError('FIT leaf identity')
            if tau!=.1 or any(not np.isfinite(v) for v in value.values()):raise ValueError('Fixed soft bank values')
        if shared:
            counts,_=g.field_statistics(trees);e=c.trajectory[c.settings['burn']+(k+1)*c.settings['thin']-1]
            for name,value in field.field_summary(c.field_states[k],counts).items():
                if abs(e[name]-value)>1e-12:raise ValueError('Actual field summary not actual state')
    if shared:
        counts,_=g.field_statistics(c.draws[-1][0])
        if not np.array_equal(counts,c.final_counts):raise ValueError('Current count vs actual final tree')
    f=c.functions(x[:,:22]);median=c.decode(x[:,:22],'predictive_median')
    if np.abs(ndtr((median[None]-f)/(np.array(c.sigmas)[:,None]*c.width)).mean(0)-.5).max()>1e-10:raise ValueError('Actual CDF median')


for path in sorted((phase/'results').glob('*/RESULT.json')):
    r = read(path); job = read(phase/'jobs'/(r['id']+'.json')); out = path.parent
    if r['sources'] != session['sources'] or job['sources'] != session['sources'] or job['config'] != r['config'] or job['seed'] != session['seed']:
        raise ValueError('Source/config/seed mismatch')
    if sha(job['data']) != r['data_sha256'] or job['data_sha256'] != r['data_sha256']: raise ValueError('Data identity')
    for name, key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(out/name) != r[key]: raise ValueError('Artifact identity')
    d = dict(np.load(job['data'], allow_pickle=False)); pred = dict(np.load(out/'prediction.npz', allow_pickle=False))
    if not np.array_equal(pred['query_ids'], d['query_ids']) or set(d['fit_ids']) & set(d['query_ids']): raise ValueError('FIT/query IDs')
    model = pickle.loads((out/'model.pkl').read_bytes())
    if not np.array_equal(model.predict(d['query_x']), pred['prediction']): raise ValueError('Saved inference')
    cv = read(out/'CURVES.json'); selected = next(c for c in cv if c['step'] == r['steps'])
    fm = metric(d['fit_y'], model.predict(d['fit_x']))
    if any(abs(fm[k]-selected['training'][k]) > 1e-9 for k in fm): raise ValueError('Selected FIT score')
    if r['stage'] == 'inner':
        actual = metric(d['selection_y'], pred['prediction'])
        if any(abs(actual[k]-r['metrics'][k]) > 1e-10 or abs(actual[k]-selected['selection'][k]) > 1e-10 for k in actual): raise ValueError('Inner metric')
    else:
        if set(d) != {'fit_x','fit_y','fit_ids','query_x','query_ids'}: raise ValueError('Worker sees query truth')
        if not any(c['config'] == r['config'] and c['steps'] == r['steps'] and c['fold'] == r['fold'] for c in frozen['selected']): raise ValueError('Unfrozen outer state')
        ref = ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
        if sha(ref) != session['metrics_only_sha256'][r['fold']]: raise ValueError('Metric source')
        truth = dict(np.load(ref, allow_pickle=False))
        if not np.array_equal(truth['ids'], pred['query_ids']): raise ValueError('Metric IDs')
        actual = metric(truth['y'], pred['prediction']); outer_values[r['id']] = actual
    if r['config']['method'] == 't2_control':
        parent = d['parent_prediction'] if r['stage'] == 'inner' else truth['parent']
        if not np.array_equal(parent, pred['prediction']): raise ValueError('Actual T2 control')
    if r['config']['method'] in ('soft_posterior_trees','shared_field_posterior'):
        if sha(out/'STAGES.json') != r['stage_events_sha256']: raise ValueError('Actual event hash')
        events = read(out/'STAGES.json')
        if r['stage'] == 'inner' and r['steps'] != cv[max(range(len(cv)), key=lambda k: cv[k]['selection']['score'])]['step']:
            raise ValueError('Own-inner selection changed')
        if r['config']['origin'] == 'residual':
            if not all(c['original_Iron_exact'] for c in cv) or not np.array_equal(pred['prediction'][:, 0], d['query_x'][:, 22]): raise ValueError('Old Iron changed')
        else:
            q = d['query_x'].copy(); q[:, 22:] = np.nan
            if not np.array_equal(model.predict(q), pred['prediction']): raise ValueError('Direct reads parent slots')
        expected = (hard.DEFAULT['burn']+hard.DEFAULT['retain']*hard.DEFAULT['thin'])*(1 if r['config']['origin'] == 'residual' else 2)
        if len(events) != (expected if r['stage'] == 'inner' or r['steps'] == 1 else 0): raise ValueError('Actual event budget')
        if r['stage'] == 'inner':
            mod = field if r['config']['method'] == 'shared_field_posterior' else soft
            key = (r['fold'], r['config']['method'], r['config']['origin'], r['config'].get('fields', 'old_soft'))
            if key not in cache:
                complete = mod.create(r['config']); complete.fit(d['fit_x'], d['fit_y'], fixed=1, seed=job['seed'])
                cache[key] = complete.chains
                if mod in (soft,field):
                    for c in complete.chains: check_soft_bank(c, d['fit_x'])
            complete = mod.create(r['config']); complete.chains = cache[key]; complete.initial = np.median(d['fit_y'], axis=0)
            reconstructed = [dict(target=j, **e) for j, c in enumerate(complete.chains) for e in c.trajectory]
            if reconstructed != events: raise ValueError('Full FIT-only reconstructed event chain differs')
            if [c.bank_sha256 for c in complete.chains] != [c['bank_sha256'] for c in cv[-1]['diagnostics']]: raise ValueError('Full bank hash')
            if [c.burn_state_sha256 for c in complete.chains] != [c['burn_state_sha256'] for c in cv[-1]['diagnostics']]: raise ValueError('Burn state hash')
            for labels, x, reported in [(d['fit_y'],d['fit_x'],cv[-1]['training']),(d['selection_y'],d['query_x'],cv[-1]['selection'])]:
                computed = metric(labels, complete.predict(x))
                if any(abs(computed[k]-reported[k]) > 1e-9 for k in computed): raise ValueError('Completed decoder metric')
            complete_models[r['id']] = complete
        elif r['steps'] == 1 and r['config']['method'] in ('soft_posterior_trees','shared_field_posterior'):
            for c in model.chains: check_soft_bank(c, d['fit_x'])
        curve_rows.append(dict(id=r['id'], first=cv[0], selected=selected, last=cv[-1], curves_sha256=sha(out/'CURVES.json'),
            stages_sha256=sha(out/'STAGES.json'), complete_sampler_summary=dict(sweeps=len(events),
                accepted_moves=sum(e['accepted_moves'] for e in events), actual_grows=sum(e['actual_grows'] for e in events),
                actual_prunes=sum(e['actual_prunes'] for e in events), actual_bandwidth_accepts=sum(e.get('bandwidth_accepted',0) for e in events), actual_field_accepts=sum(e.get('field_accepted',0) for e in events),
                field_probability_L1_motion=sum(e.get('field_probability_L1_change',0.) for e in events),
                maximum_partial_sum_error=max((e['partial_sum_max_error'] for e in events),default=0.),
                first_sweeps=events[:3], last_sweeps=events[-3:]), private_tree_cuts_leaf_bandwidth_arrays_not_copied=True))
    evidence.append(dict(id=r['id'], stage=r['stage'], fold=r['fold'], steps=r['steps'], source_data_model_prediction_hashes_valid=True,
        saved_inference_exact=True, selected_FIT_metric_valid=True, recomputed_metrics=actual, result_sha256=sha(path), curves_sha256=sha(out/'CURVES.json')))
expected_inner = len(session['grammar'])*3
expected_outer = len({f"{c['config']['id']}_{c['fold']}" for c in frozen['selected']})
if len(evidence) != expected_inner+expected_outer: raise ValueError('Partial phase')
outer = read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    if any(abs(outer_values[row['job_id']][k]-row['metrics'][k]) > 1e-10 for k in row['metrics']): raise ValueError('Outer report metric')
controls = []; paired = []
names = ['S_time_fixed']+[c['id'] for c in field.recommended_configs()]
for fold in ('dev0','dev1','dev2'):
    for current, old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual'),('S_time_fixed','S_time_fixed')]:
        a = phase/'results'/f'inner_{current}_{fold}'
        b = ROOT/('soft_origin_v21' if current == 'S_time_fixed' else 'score_supervision_v6')/'results'/f'inner_{old}_{fold}'
        pa = dict(np.load(a/'prediction.npz', allow_pickle=False)); pb = dict(np.load(b/'prediction.npz', allow_pickle=False))
        if not np.array_equal(pa['prediction'], pb['prediction']) or not np.array_equal(pa['query_ids'], pb['query_ids']) or read(a/'RESULT.json')['steps'] != read(b/'RESULT.json')['steps'] or read(a/'CURVES.json') != read(b/'CURVES.json'):
            raise ValueError('Actual historical control drift')
        if current == 'S_time_fixed' and read(a/'STAGES.json') != read(b/'STAGES.json'): raise ValueError('Actual full hard events')
        controls.append(dict(current=a.name, actual_prior=b.name, predictions_IDs_steps_full_curves_exact=True))
    a=complete_models[f'inner_F_time_shared_{fold}'];b=complete_models[f'inner_F_time_last_{fold}'];u=complete_models[f'inner_F_time_uniform_{fold}']
    da=complete_models[f'inner_F_direct_shared_{fold}'];du=complete_models[f'inner_F_direct_uniform_{fold}']
    if a.chains[0].bank_sha256!=b.chains[0].bank_sha256:raise ValueError('Actual shared bank mean/last')
    burn=a.chains[0].settings['burn']
    for ca,cb in [(a.chains[0],u.chains[0])]+list(zip(da.chains,du.chains)):
        if ca.burn_state_sha256!=cb.burn_state_sha256 or ca.trajectory[:burn]!=cb.trajectory[:burn]:raise ValueError('Actual uniform/shared burn')
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    cv={n:read(phase/'results'/f'inner_{n}_{fold}'/'CURVES.json') for n in names}
    paired.append(dict(fold=fold,same_actual_learned_bank_mean_last=True,same_actual_uniform_field_burn_Time_and_dual=True,
        completed_shared_minus_uniform_Time_FIT=cv['F_time_shared'][-1]['training']['score']-cv['F_time_uniform'][-1]['training']['score'],
        completed_shared_minus_uniform_Time_inner=cv['F_time_shared'][-1]['selection']['score']-cv['F_time_uniform'][-1]['selection']['score'],
        completed_shared_minus_uniform_direct_FIT=cv['F_direct_shared'][-1]['training']['score']-cv['F_direct_uniform'][-1]['training']['score'],
        completed_shared_minus_uniform_direct_inner=cv['F_direct_shared'][-1]['selection']['score']-cv['F_direct_uniform'][-1]['selection']['score'],
        completed_uniform_field_minus_actual_soft_inner=cv['F_time_uniform'][-1]['selection']['score']-cv['S_time_fixed'][-1]['selection']['score'],
        completed_mean_minus_last_inner=cv['F_time_shared'][-1]['selection']['score']-cv['F_time_last'][-1]['selection']['score'],
        full_shared_diagnostics=cv['F_time_shared'][-1]['diagnostics'],
        completed_FIT={n:cv[n][-1]['training']['score'] for n in names},
        completed_inner={n:cv[n][-1]['selection']['score'] for n in names},
        selected_steps={n:rows[n]['steps'] for n in names},
        deltas_vs_actual_strong_parent={n:rows[n]['delta_vs_actual_previous_winner'] for n in names}))
replay = read(phase/'POLICY_REPLAY.json')
rp = [dict(fold=w['fold'], static_probes=len(w['static']), learned_probes=len(w['learned']), same_terminal_best=w['static'][-1]['best'] == w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json', dict(all_new_complete_curves_and_sampler_events_read=True, rows=curve_rows,
    actual_rejected_inner_banks_reconstructed_FIT_only=True, private_model_tree_leaf_bandwidth_weights_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json', dict(status='complete_independent_local_review', all_checks_passed=True,
    completed_unique_jobs=len(evidence), inner_jobs=expected_inner, outer_jobs=expected_outer, failed_jobs=0, evidence=evidence,
    actual_historical_controls=controls, paired_comparisons=paired, winner_aggregates=outer['aggregates'], policy_replay=rp,
    complete_actual_inner_states_audited_without_selection_or_reward_changes=True, scientific_promotion=False,
    promotion_requires_root_interpretation=True, official_score_used=False, new_submission_created=False,
    reused_development_folds=True, original689_not_exploration_reward=True, finite_related_replay_not_proven_policy_uplift=True,
    finite_sampler_convergence_proven=False, noise_floor_calibrated=False))
write(phase/'reviewed_jobs.json', dict(reviewed=[dict(job=r['id'], result_sha256=r['result_sha256']) for r in evidence], complete_source_bound_review=True))
print(dict(reviewed=len(evidence),paired=paired,winner_aggregates=outer['aggregates']))
