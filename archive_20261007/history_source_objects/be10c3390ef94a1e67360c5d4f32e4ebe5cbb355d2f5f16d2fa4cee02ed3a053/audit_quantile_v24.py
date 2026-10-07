"""Independently reconstruct complete soft banks; never reselect a model."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import copy
import importlib
import pickle
import sys
import numpy as np
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
THREAD_LIMIT=threadpool_limits(1)
from common import ROOT, read, write, sha, metric, offline
phase = ROOT/'quantile_origin_v24'
if not (phase/'REPORT.json').exists(): raise RuntimeError('Complete stage required')
gate = read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['query_truth_not_opened'] or not gate['actual_Gaussian_twelve_full_trajectories_exact']:
    raise ValueError('Pre-truth actual control gate required')
session = read(phase/'SESSION.json'); frozen = read(phase/'OUTER_FREEZE.json')
for name, h in session['sources'].items():
    if sha(phase/'snapshot'/name) != h: raise ValueError('Frozen source changed')
if sha(phase/'controller.py') != session['controller_sha256']: raise ValueError('Controller drift')
sys.path.insert(0, str(phase/'snapshot'))
soft = importlib.import_module('soft_model'); field = importlib.import_module('field_model'); hard = importlib.import_module('posterior_model'); rank = importlib.import_module('rank_model'); quantile = importlib.import_module('quantile_model')
importlib.import_module('honest_model'); offline()
evidence = []; curve_rows = []; outer_values = {}; complete_models = {}; cache = {}


def check_soft_bank(c, x):
    shared = hasattr(c, 'shared')
    augmented = hasattr(c, 'latent_states')
    state = (c.cuts,c.scales,c.draws,c.sigmas,c.center,c.width)
    if shared: state = state+(c.field_states,)
    if augmented: state = state+(c.latent_states,)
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
    if augmented:
        if np.abs(quantile.laplace_mixture_median(f,np.array(c.sigmas)*c.width)-median).max()>1e-10:raise ValueError('Laplace median decoder')
        from primitives import laplace_mixture_cdf
        if np.abs(laplace_mixture_cdf(median,f,np.array(c.sigmas)*c.width)-.5).max()>1e-10:raise ValueError('Actual Laplace CDF median')
        if len(c.latent_states)!=len(c.draws):raise ValueError('FIT row latent bank count')
        for k,v in enumerate(c.latent_states):
            e=c.trajectory[c.settings['burn']+(k+1)*c.settings['thin']-1]
            if v.shape!=(len(x),) or not np.isfinite(v).all() or (v<=0).any() or e['latent_state_sha256']!=soft.digest(v):raise ValueError('Actual FIT row latent bank identity')
            if abs(c.sigmas[k]-2*e['conditional_sigma_normalized'])>1e-14:raise ValueError('Laplace scale factor')
        if sum(e['latent_L1_mean_change'] for e in c.trajectory)<=0 or sum(e['sigma_absolute_change'] for e in c.trajectory)<=0:raise ValueError('Augmented sampler inactive')
    elif np.abs(ndtr((median[None]-f)/(np.array(c.sigmas)[:,None]*c.width)).mean(0)-.5).max()>1e-10:raise ValueError('Actual Gaussian CDF median')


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
    if hasattr(model,'rank_map'):
        expected_map=rank.RankMap(d['fit_x'][:,:22])
        if model.rank_map.sha256!=expected_map.sha256 or rank.digest(model.rank_map.columns)!=expected_map.sha256:
            raise ValueError('Frozen coordinate map differs from own FIT-only features')
        for row in read(out/'CURVES.json'):
            if row['FIT_rank_map_sha256']!=expected_map.sha256:raise ValueError('Map provenance changed')
        raw_geom=field.FieldGeometry(d['fit_x'][:,:22],model.inner.settings['max_depth'],model.inner.settings['min_leaf'],model.inner.settings['cut_count'])
        rank_geom=field.FieldGeometry(model.mapped(d['fit_x'])[:,:22],model.inner.settings['max_depth'],model.inner.settings['min_leaf'],model.inner.settings['cut_count'])
        if not np.array_equal(raw_geom.masks,rank_geom.masks):raise ValueError('Actual hard FIT cells differ')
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
    if r['config']['method'] in ('shared_field_posterior','rank_field_posterior','latent_quantile_posterior'):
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
            mod = quantile if r['config']['method']=='latent_quantile_posterior' else rank if r['config']['method']=='rank_field_posterior' else field
            key=(r['fold'],r['config']['method'],r['config']['origin'],r['config']['fields'],r['config'].get('coordinates'))
            if key not in cache:
                complete=mod.create(r['config']);complete.fit(d['fit_x'],d['fit_y'],fixed=1,seed=job['seed'])
                mapped=complete.mapped(d['fit_x']) if hasattr(complete,'mapped') else d['fit_x']
                for c in complete.chains:check_soft_bank(c,mapped)
                cache[key]=complete
            complete=copy.deepcopy(cache[key])
            if hasattr(complete,'inner'):complete.inner.decoder=r['config']['decoder']
            else:complete.decoder=r['config']['decoder']
            reconstructed = [dict(target=j, **e) for j, c in enumerate(complete.chains) for e in c.trajectory]
            if reconstructed != events: raise ValueError('Full FIT-only reconstructed event chain differs')
            if [c.bank_sha256 for c in complete.chains] != [c['bank_sha256'] for c in cv[-1]['diagnostics']]: raise ValueError('Full bank hash')
            if [c.burn_state_sha256 for c in complete.chains] != [c['burn_state_sha256'] for c in cv[-1]['diagnostics']]: raise ValueError('Burn state hash')
            for labels, x, reported in [(d['fit_y'],d['fit_x'],cv[-1]['training']),(d['selection_y'],d['query_x'],cv[-1]['selection'])]:
                computed = metric(labels, complete.predict(x))
                if any(abs(computed[k]-reported[k]) > 1e-9 for k in computed): raise ValueError('Completed decoder metric')
            complete_models[r['id']] = complete
        elif r['steps'] == 1 and r['config']['method'] in ('shared_field_posterior','rank_field_posterior','latent_quantile_posterior'):
            for c in model.chains: check_soft_bank(c, model.mapped(d['fit_x']) if hasattr(model,'mapped') else d['fit_x'])
        curve_rows.append(dict(id=r['id'], first=cv[0], selected=selected, last=cv[-1], curves_sha256=sha(out/'CURVES.json'),
            stages_sha256=sha(out/'STAGES.json'), complete_sampler_summary=dict(sweeps=len(events),
                accepted_moves=sum(e['accepted_moves'] for e in events), actual_grows=sum(e['actual_grows'] for e in events),
                actual_prunes=sum(e['actual_prunes'] for e in events), actual_bandwidth_accepts=sum(e.get('bandwidth_accepted',0) for e in events), actual_field_accepts=sum(e.get('field_accepted',0) for e in events),
                field_probability_L1_motion=sum(e.get('field_probability_L1_change',0.) for e in events),
                maximum_partial_sum_error=max((e['partial_sum_max_error'] for e in events),default=0.),
                latent_L1_motion=sum(e.get('latent_L1_mean_change',0.) for e in events),
                sigma_absolute_motion=sum(e.get('sigma_absolute_change',0.) for e in events),
                first_sweeps=events[:3], last_sweeps=events[-3:]), private_tree_cuts_leaf_bandwidth_arrays_not_copied=True))
    print('audited '+r['id'],flush=True)
    evidence.append(dict(id=r['id'], stage=r['stage'], fold=r['fold'], steps=r['steps'], source_data_model_prediction_hashes_valid=True,
        saved_inference_exact=True, selected_FIT_metric_valid=True, recomputed_metrics=actual, result_sha256=sha(path), curves_sha256=sha(out/'CURVES.json')))
expected_inner = len(session['grammar'])*3
expected_outer = len({f"{c['config']['id']}_{c['fold']}" for c in frozen['selected']})
if len(evidence) != expected_inner+expected_outer: raise ValueError('Partial phase')
outer = read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    if any(abs(outer_values[row['job_id']][k]-row['metrics'][k]) > 1e-10 for k in row['metrics']): raise ValueError('Outer report metric')
controls = []; paired = []
names=['F_time_uniform','F_direct_uniform','R_time_uniform','R_direct_uniform']+[c['id'] for c in quantile.recommended_configs()]
for fold in ('dev0','dev1','dev2'):
    for current,old,priorphase in [('T_magnitude_time','P_magnitude_time','score_supervision_v6'),('T_magnitude_dual','P_magnitude_dual','score_supervision_v6')]+[(n,n,'shared_origin_v22' if n.startswith('F_') else 'rank_origin_v23') for n in names[:4]]:
        a=phase/'results'/f'inner_{current}_{fold}';b=ROOT/priorphase/'results'/f'inner_{old}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps'] or read(a/'CURVES.json')!=read(b/'CURVES.json'):
            raise ValueError('Actual historical control drift')
        if current.startswith(('F_','R_')) and read(a/'STAGES.json')!=read(b/'STAGES.json'):raise ValueError('Actual Gaussian full events')
        controls.append(dict(current=a.name,actual_prior=b.name,actual_phase=priorphase,predictions_IDs_steps_full_curves_exact=True))
    qmean=complete_models[f'inner_Q_time_rank_{fold}'];qlast=complete_models[f'inner_Q_time_last_{fold}'];qmedian=complete_models[f'inner_Q_time_median_{fold}']
    if len({m.chains[0].bank_sha256 for m in (qmean,qlast,qmedian)})!=1 or len({m.chains[0].burn_state_sha256 for m in (qmean,qlast,qmedian)})!=1:raise ValueError('Actual three Laplace decoders same bank')
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    cv={n:read(phase/'results'/f'inner_{n}_{fold}'/'CURVES.json') for n in names}
    def delta(left,right,split):return cv[left][-1][split]['score']-cv[right][-1][split]['score']
    paired.append(dict(fold=fold,same_actual_rank_Laplace_bank_three_decoders=True,Gaussian_Laplace_same_actual_burn_claimed=False,
        completed_Laplace_minus_Gaussian_raw_Time_FIT=delta('Q_time_raw','F_time_uniform','training'),
        completed_Laplace_minus_Gaussian_raw_Time_inner=delta('Q_time_raw','F_time_uniform','selection'),
        completed_Laplace_minus_Gaussian_rank_Time_FIT=delta('Q_time_rank','R_time_uniform','training'),
        completed_Laplace_minus_Gaussian_rank_Time_inner=delta('Q_time_rank','R_time_uniform','selection'),
        completed_Laplace_minus_Gaussian_rank_direct_FIT=delta('Q_direct_rank','R_direct_uniform','training'),
        completed_Laplace_minus_Gaussian_rank_direct_inner=delta('Q_direct_rank','R_direct_uniform','selection'),
        completed_Laplace_mean_minus_last_inner=delta('Q_time_rank','Q_time_last','selection'),
        completed_Laplace_median_minus_mean_inner=delta('Q_time_median','Q_time_rank','selection'),
        full_Laplace_diagnostics=cv['Q_time_rank'][-1]['diagnostics'],
        completed_FIT={n:cv[n][-1]['training']['score'] for n in names},
        completed_inner={n:cv[n][-1]['selection']['score'] for n in names},selected_steps={n:rows[n]['steps'] for n in names},
        deltas_vs_actual_strong_parent={n:rows[n]['delta_vs_actual_previous_winner'] for n in names}))
replay = read(phase/'POLICY_REPLAY.json')
rp = [dict(fold=w['fold'], static_probes=len(w['static']), learned_probes=len(w['learned']), same_terminal_best=w['static'][-1]['best'] == w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json', dict(all_new_complete_curves_and_sampler_events_read=True, rows=curve_rows,
    actual_rejected_inner_banks_reconstructed_FIT_only=True, private_model_tree_leaf_bandwidth_weights_not_copied=True,private_FIT_row_latents_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json', dict(status='complete_independent_local_review', all_checks_passed=True,
    completed_unique_jobs=len(evidence), inner_jobs=expected_inner, outer_jobs=expected_outer, failed_jobs=0, evidence=evidence,
    actual_historical_controls=controls, paired_comparisons=paired, winner_aggregates=outer['aggregates'], policy_replay=rp,
    complete_actual_inner_states_audited_without_selection_or_reward_changes=True, scientific_promotion=False,
    promotion_requires_root_interpretation=True, official_score_used=False, new_submission_created=False,
    reused_development_folds=True, original689_not_exploration_reward=True, finite_related_replay_not_proven_policy_uplift=True,
    finite_sampler_convergence_proven=False, noise_floor_calibrated=False))
write(phase/'reviewed_jobs.json', dict(reviewed=[dict(job=r['id'], result_sha256=r['result_sha256']) for r in evidence], complete_source_bound_review=True))
print(dict(reviewed=len(evidence),paired=paired,winner_aggregates=outer['aggregates']))
