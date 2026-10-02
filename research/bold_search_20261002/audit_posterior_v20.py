"""Independent complete-bank and matched-control review; no reselection."""
import importlib
import pickle
import sys
import numpy as np
from scipy.special import ndtr
from common import ROOT,read,write,sha,metric,offline
phase=ROOT/'posterior_origin_v20'
if not (phase/'REPORT.json').exists():raise RuntimeError('Complete stage required')
gate=read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['query_truth_not_opened']:raise ValueError('Pre-truth gate required')
session=read(phase/'SESSION.json');frozen=read(phase/'OUTER_FREEZE.json')
for name,h in session['sources'].items():
    if sha(phase/'snapshot'/name)!=h:raise ValueError('Frozen source changed')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Controller changed')
sys.path.insert(0,str(phase/'snapshot'));mod=importlib.import_module('posterior_model');importlib.import_module('honest_model');offline()
evidence=[];curve_rows=[];outer_values={};full_states={};chain_cache={}

def check_bank(chain,x):
    if chain.bank_sha256!=mod.digest((chain.cuts,chain.draws,chain.sigmas,chain.center,chain.width)):raise ValueError('Bank identity')
    settings=chain.settings;count=settings['retain'];sweeps=settings['burn']+count*settings['thin']
    if len(chain.draws)!=count or len(chain.sigmas)!=count or len(chain.trajectory)!=sweeps:raise ValueError('Incomplete bank')
    if any(t['partial_sum_max_error']>1e-10 for t in chain.trajectory):raise ValueError('Invalid partial sum')
    if any(not np.isfinite(s) or s<=0 for s in chain.sigmas):raise ValueError('Invalid sampled noise scale')
    if chain.fixed_topology:
        if len({mod.digest(trees) for trees,values in chain.draws})!=1:raise ValueError('Fixed bank topology moved')
        if any(t['proposed_moves'] for t in chain.trajectory[settings['burn']:]):raise ValueError('Fixed topology post-burn proposals')
    geometry=mod.Geometry(x[:,:22],settings['max_depth'],settings['min_leaf'],settings['cut_count'])
    if geometry.cuts!=chain.cuts:raise ValueError('Cut candidates not actual FIT')
    for trees,values in chain.draws:
        if len(trees)!=settings['trees'] or len(values)!=settings['trees']:raise ValueError('Wrong tree count')
        for tree,value in zip(trees,values):
            states=geometry.states(tree)
            if {p for p,(t,_,_) in states.items() if t is None}!=set(value):raise ValueError('Leaf parameter topology mismatch')
            if any(not np.isfinite(v) for v in value.values()):raise ValueError('Invalid leaf function')
    f=chain.functions(x[:,:22]);s=np.asarray(chain.sigmas)*chain.width
    med=chain.decode(x[:,:22],'predictive_median')
    if np.max(np.abs(ndtr((med-f)/s[:,None]).mean(0)-.5))>1e-10:raise ValueError('Actual predictive CDF median')

for path in sorted((phase/'results').glob('*/RESULT.json')):
    r=read(path);job=read(phase/'jobs'/(r['id']+'.json'));out=path.parent
    if r['sources']!=session['sources'] or job['sources']!=session['sources'] or job['config']!=r['config'] or job['seed']!=session['seed']:raise ValueError('Source/config/seed')
    if sha(job['data'])!=r['data_sha256'] or job['data_sha256']!=r['data_sha256']:raise ValueError('Data identity')
    for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(out/name)!=r[key]:raise ValueError('Artifact identity')
    d=dict(np.load(job['data'],allow_pickle=False));pred=dict(np.load(out/'prediction.npz',allow_pickle=False))
    if not np.array_equal(pred['query_ids'],d['query_ids']) or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('FIT/query identity')
    model=pickle.loads((out/'model.pkl').read_bytes())
    if not np.array_equal(model.predict(d['query_x']),pred['prediction']):raise ValueError('Saved inference')
    curves=read(out/'CURVES.json');selected=next(c for c in curves if c['step']==r['steps'])
    FIT=metric(d['fit_y'],model.predict(d['fit_x']))
    if any(abs(FIT[k]-selected['training'][k])>1e-9 for k in FIT):raise ValueError('Selected FIT metric')
    if r['stage']=='inner':
        actual=metric(d['selection_y'],pred['prediction'])
        if any(abs(actual[k]-r['metrics'][k])>1e-10 or abs(actual[k]-selected['selection'][k])>1e-10 for k in actual):raise ValueError('Inner metric')
    else:
        if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Query truth in model data')
        if not any(c['config']==r['config'] and c['steps']==r['steps'] and c['fold']==r['fold'] for c in frozen['selected']):raise ValueError('Unfrozen outer')
        ref=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
        if sha(ref)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric source')
        truth=dict(np.load(ref,allow_pickle=False))
        if not np.array_equal(truth['ids'],pred['query_ids']):raise ValueError('Metric IDs')
        actual=metric(truth['y'],pred['prediction']);outer_values[r['id']]=actual
    if r['config']['method']=='t2_control':
        parent=d['parent_prediction'] if r['stage']=='inner' else truth['parent']
        if not np.array_equal(parent,pred['prediction']):raise ValueError('Actual T2 drift')
    if r['config']['method']=='posterior_additive_trees':
        if sha(out/'STAGES.json')!=r['stage_events_sha256']:raise ValueError('Full trajectory hash')
        events=read(out/'STAGES.json')
        if r['stage']=='inner' and r['steps']!=max(range(len(curves)),key=lambda k:curves[k]['selection']['score']):raise ValueError('Wrong own-inner step')
        if r['config']['origin']=='residual':
            if not all(c['original_Iron_exact'] for c in curves) or not np.array_equal(pred['prediction'][:,0],d['query_x'][:,22]):raise ValueError('Old Iron changed')
        else:
            q=d['query_x'].copy();q[:,22:]=np.nan
            if not np.array_equal(model.predict(q),pred['prediction']):raise ValueError('Direct reads parent')
        expected=(mod.DEFAULT['burn']+mod.DEFAULT['retain']*mod.DEFAULT['thin'])*(1 if r['config']['origin']=='residual' else 2)
        if len(events)!=(expected if r['stage']=='inner' or r['steps']==1 else 0):raise ValueError('Incomplete actual sweeps')
        if r['stage']=='inner':
            key=(r['fold'],r['config']['origin'],r['config']['topology'])
            if key not in chain_cache:
                complete=mod.create(r['config']);complete.fit(d['fit_x'],d['fit_y'],fixed=1,seed=job['seed'])
                chain_cache[key]=complete.chains
                for chain in complete.chains:check_bank(chain,d['fit_x'])
            complete=mod.create(r['config']);complete.chains=chain_cache[key];complete.initial=np.median(d['fit_y'],axis=0)
            reconstructed=[dict(target=j,**event) for j,c in enumerate(complete.chains) for event in c.trajectory]
            if reconstructed!=events:raise ValueError('FIT-only full sampler reconstruction differs')
            if [c.bank_sha256 for c in complete.chains]!=[d['bank_sha256'] for d in curves[-1]['diagnostics']]:raise ValueError('Complete bank identity differs')
            for j,c in enumerate(complete.chains):
                if c.burn_state_sha256!=curves[-1]['diagnostics'][j]['burn_state_sha256']:raise ValueError('Burn state differs')
            for labels,x,record in [(d['fit_y'],d['fit_x'],curves[-1]['training']),(d['selection_y'],d['query_x'],curves[-1]['selection'])]:
                computed=metric(labels,complete.predict(x))
                if any(abs(computed[k]-record[k])>1e-9 for k in computed):raise ValueError('Full posterior decoder score differs')
            full_states[r['id']]=complete
        elif r['steps']==1:
            for chain in model.chains:check_bank(chain,d['fit_x'])
        curve_rows.append(dict(id=r['id'],first=curves[0],selected=selected,last=curves[-1],
            curves_sha256=sha(out/'CURVES.json'),stages_sha256=sha(out/'STAGES.json'),
            complete_sampler_summary=dict(sweeps=len(events),accepted_moves=sum(e['accepted_moves'] for e in events),
                actual_grows=sum(e['actual_grows'] for e in events),actual_prunes=sum(e['actual_prunes'] for e in events),
                maximum_partial_sum_error=max((e['partial_sum_max_error'] for e in events),default=0.),
                first_sweeps=events[:3],last_sweeps=events[-3:]),private_topology_cuts_leaf_functions_not_copied=True))
    evidence.append(dict(id=r['id'],stage=r['stage'],fold=r['fold'],steps=r['steps'],source_data_model_prediction_hashes_valid=True,
        saved_inference_exact=True,selected_FIT_metric_valid=True,recomputed_metrics=actual,result_sha256=sha(path),curves_sha256=sha(out/'CURVES.json')))
expected_inner=len(session['grammar'])*3
expected_outer=len({f"{c['config']['id']}_{c['fold']}" for c in frozen['selected']})
if len(evidence)!=expected_inner+expected_outer:raise ValueError('Partial batch')
outer=read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    if any(abs(outer_values[row['job_id']][k]-row['metrics'][k])>1e-10 for k in row['metrics']):raise ValueError('Outer metrics')
controls=[];paired=[]
names=tuple(c['id'] for c in mod.recommended_configs())
for fold in ('dev0','dev1','dev2'):
    for current,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
        a=phase/'results'/f'inner_{current}_{fold}';b=ROOT/'score_supervision_v6/results'/f'inner_{old}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps'] or read(a/'CURVES.json')!=read(b/'CURVES.json'):raise ValueError('Historical strong control drift')
        controls.append(dict(current=a.name,actual_prior=b.name,predictions_IDs_steps_full_curves_exact=True))
    a=full_states[f'inner_B_time_mean_{fold}'];b=full_states[f'inner_B_time_last_{fold}'];c=full_states[f'inner_B_time_predictive_median_{fold}'];fixed=full_states[f'inner_B_time_fixed_{fold}']
    if len({m.chains[0].bank_sha256 for m in (a,b,c)})!=1:raise ValueError('Actual same-bank decoder pairing')
    burn=a.chains[0].settings['burn']
    if a.chains[0].burn_state_sha256!=fixed.chains[0].burn_state_sha256 or a.chains[0].trajectory[:burn]!=fixed.chains[0].trajectory[:burn]:raise ValueError('Actual same-burn topology pairing')
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    cv={n:read(phase/'results'/f'inner_{n}_{fold}'/'CURVES.json') for n in names}
    paired.append(dict(fold=fold,same_actual_moving_bank_mean_last_median=True,same_actual_burnin_fixed_topology=True,
        completed_mean_minus_last_FIT=cv['B_time_mean'][-1]['training']['score']-cv['B_time_last'][-1]['training']['score'],
        completed_mean_minus_last_inner=cv['B_time_mean'][-1]['selection']['score']-cv['B_time_last'][-1]['selection']['score'],
        completed_moving_minus_fixed_FIT=cv['B_time_mean'][-1]['training']['score']-cv['B_time_fixed'][-1]['training']['score'],
        completed_moving_minus_fixed_inner=cv['B_time_mean'][-1]['selection']['score']-cv['B_time_fixed'][-1]['selection']['score'],
        completed_median_minus_mean_inner=cv['B_time_predictive_median'][-1]['selection']['score']-cv['B_time_mean'][-1]['selection']['score'],
        full_mean_diagnostics=cv['B_time_mean'][-1]['diagnostics'],selected_steps={n:rows[n]['steps'] for n in names},
        deltas_vs_actual_strong_parent={n:rows[n]['delta_vs_actual_previous_winner'] for n in names}))
replay=read(phase/'POLICY_REPLAY.json')
rp=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_complete_curves_and_sampler_events_read=True,rows=curve_rows,
    actual_rejected_inner_banks_reconstructed_FIT_only=True,private_model_topologies_functions_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_independent_local_review',all_checks_passed=True,
    completed_unique_jobs=len(evidence),inner_jobs=expected_inner,outer_jobs=expected_outer,failed_jobs=0,evidence=evidence,
    actual_historical_controls=controls,paired_comparisons=paired,winner_aggregates=outer['aggregates'],policy_replay=rp,
    complete_actual_inner_states_audited_without_selection_or_reward_changes=True,
    scientific_promotion=False,promotion_requires_root_interpretation=True,official_score_used=False,new_submission_created=False,
    reused_development_folds=True,original689_not_exploration_reward=True,finite_related_replay_not_proven_policy_uplift=True,
    finite_sampler_convergence_proven=False,noise_floor_calibrated=False))
write(phase/'reviewed_jobs.json',dict(reviewed=[dict(job=r['id'],result_sha256=r['result_sha256']) for r in evidence],complete_source_bound_review=True))
print(dict(reviewed=len(evidence),paired=paired,winner_aggregates=outer['aggregates']))
