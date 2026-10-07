"""Independently validate completed role-separated solves and actual controls."""
import importlib
import pickle
import sys
import numpy as np
from common import ROOT,read,write,sha,metric,offline

phase=ROOT/'disjoint_origin_v19'
if not (phase/'REPORT.json').exists():raise RuntimeError('Entire finite stage required')
gate=read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['query_truth_not_opened']:raise ValueError('Pre-truth gate required')
session=read(phase/'SESSION.json');frozen=read(phase/'OUTER_FREEZE.json')
for name,digest in session['sources'].items():
    if sha(phase/'snapshot'/name)!=digest:raise ValueError('Frozen source changed')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Controller changed')
sys.path.insert(0,str(phase/'snapshot'))
mod=importlib.import_module('disjoint_model');importlib.import_module('honest_model');offline()
evidence=[];curve_rows=[];outer_values={};full_checks={}

def check_heads(model,data,diagnostics,seed):
    expected=mod.roles(len(data['fit_x']),seed);budget=len(data['fit_x'])//2
    raw=np.asarray(data['fit_x'][:,:22],np.float32)
    targets=((data['fit_y'][:,1]-data['fit_x'][:,23])/model.units[1])[:,None] if model.residual else data['fit_y']/model.units
    raw_targets=data['fit_y'][:,1:2] if model.residual else data['fit_y']
    flat=[h for heads in model.heads for h in heads]
    if len(flat)!=len(diagnostics):raise ValueError('Head diagnostics count')
    for h,d in zip(flat,diagnostics):
        direction=h['direction'];j=h['target'];generation,other=expected[direction]
        estimation=(generation if model.mode=='self' else other)[:budget]
        if not np.array_equal(h['generation_indices'],generation) or not np.array_equal(h['estimation_indices'],estimation):raise ValueError('Actual role positions changed')
        overlap=len(set(data['fit_ids'][generation])&set(data['fit_ids'][estimation]))
        if overlap!=d['role_overlap'] or (model.mode=='disjoint' and overlap):raise ValueError('True label-role IDs overlap')
        if mod.digest(generation)!=d['generation_role_sha256'] or mod.digest(estimation)!=d['estimation_role_sha256'] or mod.digest(h['rules'])!=d['dictionary_sha256']:raise ValueError('Actual role/dictionary hash mismatch')
        D=model._design(data['fit_x'],h);support=D[:,1:].mean(0)
        if not ((support>0)&(support<1)).all() or len(h['rules'])!=d['rule_count']:raise ValueError('FIT-only support')
        if sum(len(r)>=2 for r in h['rules'])!=d['multi_field_rule_count']:raise ValueError('Interaction count')
        if model.dictionary=='interaction' and any(len(r)<2 for r in h['rules']):raise ValueError('Multi-field scope')
        # Reconstruct the actual sampled generator targets, not a teacher residual.
        for index,tree in enumerate(h['trees']):
            rng=np.random.default_rng(seed+170003*j+290021*direction+index*104729)
            sample=rng.choice(generation,max(2,len(generation)//2),replace=False)
            paths=tree.decision_path(raw[sample]).tocsc()
            for node in range(tree.tree_.node_count):
                subset=paths.indices[paths.indptr[node]:paths.indptr[node+1]]
                if len(subset) and abs(float(tree.tree_.value[node,0,0])-float(raw_targets[sample[subset],j].mean()))>1e-8:raise ValueError('Generator used non-raw labels')
        if model.dictionary=='leaf':
            local=np.mean([rsp['response'][tree.apply(raw)] for tree,rsp in zip(h['trees'],h['local_responses'])],axis=0)
            if np.max(np.abs(D@h['local_coef']-local))>1e-10:raise ValueError('Actual local response reconstruction')
        cert=h['solver']
        if cert:
            primal=float(np.mean(np.abs(D[estimation]@h['coef']-targets[estimation,j]))+.001*np.abs(h['coef'][1:]).sum())
            if abs(primal-cert['primal_objective'])>1e-9 or cert!=d['solver']:raise ValueError('Actual estimation-only LP objective')
        if abs(float(np.mean(np.abs(D[estimation]@h['coef']-targets[estimation,j])))-d['estimation_learned_MAE'])>1e-10:raise ValueError('Actual head metric')

for path in sorted((phase/'results').glob('*/RESULT.json')):
    r=read(path);job=read(phase/'jobs'/(r['id']+'.json'));folder=path.parent
    if r['sources']!=session['sources'] or job['sources']!=session['sources'] or job['config']!=r['config'] or job['seed']!=session['seed']:raise ValueError('Source/config/seed mismatch')
    if sha(job['data'])!=r['data_sha256'] or job['data_sha256']!=r['data_sha256']:raise ValueError('Data changed')
    for filename,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(folder/filename)!=r[key]:raise ValueError('Artifact changed')
    data=dict(np.load(job['data'],allow_pickle=False));pred=dict(np.load(folder/'prediction.npz',allow_pickle=False))
    if not np.array_equal(pred['query_ids'],data['query_ids']) or set(data['fit_ids'])&set(data['query_ids']):raise ValueError('FIT/query IDs')
    model=pickle.loads((folder/'model.pkl').read_bytes())
    if not np.array_equal(model.predict(data['query_x']),pred['prediction']):raise ValueError('Saved inference changed')
    curves=read(folder/'CURVES.json');selected=next(c for c in curves if c['step']==r['steps'])
    saved_fit=metric(data['fit_y'],model.predict(data['fit_x']))
    if any(abs(saved_fit[k]-selected['training'][k])>1e-9 for k in saved_fit):raise ValueError('Saved FIT metric')
    if r['stage']=='inner':
        actual=metric(data['selection_y'],pred['prediction'])
        if any(abs(actual[k]-r['metrics'][k])>1e-10 or abs(actual[k]-selected['selection'][k])>1e-10 for k in actual):raise ValueError('Inner metric')
    else:
        if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer truth in model input')
        if not any(c['config']==r['config'] and c['steps']==r['steps'] and c['fold']==r['fold'] for c in frozen['selected']):raise ValueError('Unfrozen outer choice')
        ref=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
        if sha(ref)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric source')
        truth=dict(np.load(ref,allow_pickle=False))
        if not np.array_equal(truth['ids'],pred['query_ids']):raise ValueError('Metric identity')
        actual=metric(truth['y'],pred['prediction']);outer_values[r['id']]=actual
    if r['config']['method']=='t2_control':
        parent=data['parent_prediction'] if r['stage']=='inner' else truth['parent']
        if not np.array_equal(pred['prediction'],parent):raise ValueError('Actual T2 drift')
    if r['config']['method']=='disjoint_rule_absolute':
        if sha(folder/'STAGES.json')!=r['stage_events_sha256']:raise ValueError('Solve events changed')
        events=read(folder/'STAGES.json');count=1 if r['stage']=='inner' else r['steps']
        if len(events)!=count or any(not e['full_solve_completed'] for e in events):raise ValueError('Incomplete actual solve')
        if r['stage']=='inner' and r['steps']!=max(range(len(curves)),key=lambda k:curves[k]['selection']['score']):raise ValueError('Wrong own-inner choice')
        if r['config']['origin']=='residual':
            if not all(c['original_Iron_exact'] for c in curves) or not np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]):raise ValueError('Old Iron changed')
        else:
            altered=data['query_x'].copy();altered[:,22:]=np.nan
            if not np.array_equal(model.predict(altered),pred['prediction']):raise ValueError('Direct reads teacher')
        for c in curves:
            for d in c['diagnostics']:
                if d['local_reconstruction_error'] is not None and d['local_reconstruction_error']>1e-10:raise ValueError('Invalid leaf reconstruction')
                cert=d['solver']
                if cert and (not cert['numerical_optimality_checked'] or cert['primal_dual_gap']>2e-6 or cert['stationarity']>2e-6):raise ValueError('Invalid LP certificate')
        # Deterministic FIT-only reconstruction audits rejected step1 artifacts too.
        # It never updates graph/step or policy, and is not counted as a new job.
        if r['stage']=='inner':
            complete=mod.create(r['config']);result=complete.fit(data['fit_x'],data['fit_y'],fixed=1,seed=job['seed'])
            for a,b in zip(result['curves'],curves):
                if a['training']!=b['training'] or a['diagnostics']!=b['diagnostics']:raise ValueError('Complete FIT state reconstruction differs')
            score=metric(data['selection_y'],complete.predict(data['query_x']))
            if any(abs(score[k]-curves[-1]['selection'][k])>1e-10 for k in score):raise ValueError('Complete step selection metric')
            check_heads(complete,data,curves[-1]['diagnostics'],job['seed'])
            full_checks[r['id']]=complete
        elif r['steps']==1:check_heads(model,data,selected['diagnostics'],job['seed'])
        curve_rows.append(dict(id=r['id'],first=curves[0],selected=selected,last=curves[-1],
            complete_curves_sha256=sha(folder/'CURVES.json'),complete_stages_sha256=sha(folder/'STAGES.json'),
            private_role_IDs_rules_coefficients_not_copied=True))
    evidence.append(dict(id=r['id'],stage=r['stage'],fold=r['fold'],steps=r['steps'],source_data_model_prediction_hashes_valid=True,
        saved_inference_exact=True,selected_FIT_metric_valid=True,recomputed_metrics=actual,result_sha256=sha(path),curves_sha256=sha(folder/'CURVES.json')))

expected_inner=len(session['grammar'])*3
expected_outer=len({f"{c['config']['id']}_{c['fold']}" for c in frozen['selected']})
if len(evidence)!=expected_inner+expected_outer:raise ValueError('Partial batch')
outer=read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    if any(abs(outer_values[row['job_id']][k]-row['metrics'][k])>1e-10 for k in row['metrics']):raise ValueError('Outer metric differs')
controls=[];paired=[]
names=tuple(c['id'] for c in mod.recommended_configs())
for fold in ('dev0','dev1','dev2'):
    for current,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
        a=phase/'results'/f'inner_{current}_{fold}';b=ROOT/'score_supervision_v6/results'/f'inner_{old}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps'] or read(a/'CURVES.json')!=read(b/'CURVES.json'):raise ValueError('Historical forest drift')
        controls.append(dict(current=a.name,actual_prior=b.name,predictions_IDs_steps_full_curves_exact=True))
    paths=[phase/'results'/f'inner_{name}_{fold}'/'CURVES.json' for name in names[:3]]
    curves=[read(p) for p in paths];models=[full_checks[f'inner_{name}_{fold}'] for name in names[:3]]
    for direction in range(2):
        a,b,c=[m.heads[direction][0] for m in models]
        if a['rules']!=b['rules'] or b['rules']!=c['rules']:raise ValueError('Actual paired dictionaries')
        if len(a['estimation_indices'])!=len(b['estimation_indices']):raise ValueError('Unequal coefficient budgets')
        if not np.array_equal(b['estimation_indices'],c['estimation_indices']) or not np.array_equal(b['local_coef'],c['local_coef']):raise ValueError('Actual local paired starting function')
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    paired.append(dict(fold=fold,same_actual_dictionary_and_equal_coefficient_budget=True,same_disjoint_roles_and_local_start_exact=True,
        completed_disjoint_minus_self_FIT=curves[1][-1]['training']['score']-curves[0][-1]['training']['score'],
        completed_disjoint_minus_self_inner=curves[1][-1]['selection']['score']-curves[0][-1]['selection']['score'],
        completed_joint_minus_local_FIT=curves[1][-1]['training']['score']-curves[2][-1]['training']['score'],
        completed_joint_minus_local_inner=curves[1][-1]['selection']['score']-curves[2][-1]['selection']['score'],
        full_disjoint_diagnostics=curves[1][-1]['diagnostics'],selected_steps={n:rows[n]['steps'] for n in names},
        deltas_vs_actual_strong_parent={n:rows[n]['delta_vs_actual_previous_winner'] for n in names}))
replay=read(phase/'POLICY_REPLAY.json')
rp=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_complete_curves_and_solve_events_read=True,rows=curve_rows,
    rejected_inner_step1_reconstructed_from_FIT_only=True,private_model_role_IDs_rules_coefficients_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_independent_local_review',all_checks_passed=True,
    completed_unique_jobs=len(evidence),inner_jobs=expected_inner,outer_jobs=expected_outer,failed_jobs=0,evidence=evidence,
    actual_historical_controls=controls,paired_comparisons=paired,winner_aggregates=outer['aggregates'],policy_replay=rp,
    complete_actual_inner_states_audited_without_selection_or_reward_changes=True,
    scientific_promotion=False,promotion_requires_root_interpretation=True,official_score_used=False,new_submission_created=False,
    reused_development_folds=True,original689_not_exploration_reward=True,finite_related_replay_not_proven_policy_uplift=True,noise_floor_calibrated=False))
write(phase/'reviewed_jobs.json',dict(reviewed=[dict(job=r['id'],result_sha256=r['result_sha256']) for r in evidence],complete_source_bound_review=True))
print(dict(reviewed=len(evidence),paired=paired,winner_aggregates=outer['aggregates']))
