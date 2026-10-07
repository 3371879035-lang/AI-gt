"""Root audit actual rule solves, paired dictionaries and complete artifacts."""
import importlib
import pickle
import sys
import numpy as np
from common import ROOT,read,write,sha,metric,offline
phase=ROOT/'rule_origin_v18'
if not (phase/'REPORT.json').exists():raise RuntimeError('Require entire finite stage, do not read partial outer')
gate=read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['query_truth_not_opened']:raise ValueError('Pre-truth gate required')
session=read(phase/'SESSION.json');frozen=read(phase/'OUTER_FREEZE.json')
for name,digest in session['sources'].items():
    if sha(phase/'snapshot'/name)!=digest:raise ValueError('Frozen source changed')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Controller changed')
sys.path.insert(0,str(phase/'snapshot'));rules=importlib.import_module('rule_model');importlib.import_module('honest_model');offline()
evidence=[];curve_rows=[];outer_values={}
for path in sorted((phase/'results').glob('*/RESULT.json')):
    r=read(path);job=read(phase/'jobs'/(r['id']+'.json'));folder=path.parent
    if r['sources']!=session['sources'] or job['sources']!=session['sources'] or job['config']!=r['config'] or job['seed']!=session['seed']:raise ValueError('Source/config/seed mismatch')
    if sha(job['data'])!=r['data_sha256'] or job['data_sha256']!=r['data_sha256']:raise ValueError('Data identity changed')
    for filename,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(folder/filename)!=r[key]:raise ValueError('Artifact changed')
    data=dict(np.load(job['data'],allow_pickle=False));pred=dict(np.load(folder/'prediction.npz',allow_pickle=False))
    if not np.array_equal(pred['query_ids'],data['query_ids']) or set(data['fit_ids'])&set(data['query_ids']):raise ValueError('ID isolation')
    model=pickle.loads((folder/'model.pkl').read_bytes())
    if not np.array_equal(model.predict(data['query_x']),pred['prediction']):raise ValueError('Saved inference differs')
    curves=read(folder/'CURVES.json');selected=next(c for c in curves if c['step']==r['steps'])
    saved_fit=metric(data['fit_y'],model.predict(data['fit_x']))
    if any(abs(saved_fit[k]-selected['training'][k])>1e-9 for k in saved_fit):raise ValueError('Selected FIT metric differs')
    if r['stage']=='inner':
        actual=metric(data['selection_y'],pred['prediction'])
        if any(abs(actual[k]-r['metrics'][k])>1e-10 or abs(actual[k]-selected['selection'][k])>1e-10 for k in actual):raise ValueError('Inner metric differs')
        if r['config']['method']=='rule_absolute_ensemble' and selected['selection']['score']!=max(c['selection']['score'] for c in curves):raise ValueError('Owninner selection invalid')
    else:
        if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Query truth in worker data')
        if not any(c['config']==r['config'] and c['steps']==r['steps'] and c['fold']==r['fold'] for c in frozen['selected']):raise ValueError('Unfrozen blind choice')
        ref=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
        if sha(ref)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric source changed')
        truth=dict(np.load(ref,allow_pickle=False))
        if not np.array_equal(truth['ids'],pred['query_ids']):raise ValueError('Metric IDs')
        actual=metric(truth['y'],pred['prediction']);outer_values[r['id']]=actual
    if r['config']['method']=='t2_control':
        parent=data['parent_prediction'] if r['stage']=='inner' else truth['parent']
        if not np.array_equal(pred['prediction'],parent):raise ValueError('Actual T2 control drift')
    if r['config']['method']=='rule_absolute_ensemble':
        if sha(folder/'STAGES.json')!=r['stage_events_sha256']:raise ValueError('Bound solve events changed')
        events=read(folder/'STAGES.json');expected_events=r['config']['max_steps'] if r['stage']=='inner' else r['steps']
        if len(events)!=expected_events or any(not e['full_solve_completed'] for e in events):raise ValueError('Finite solve incomplete')
        if r['config']['origin']=='residual':
            if not all(c['original_Iron_exact'] for c in curves) or not np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]):raise ValueError('Old Iron drift')
        else:
            altered=data['query_x'].copy();altered[:,22:]=np.nan
            if not np.array_equal(model.predict(altered),pred['prediction']):raise ValueError('Direct reads parent slots')
        for c in curves:
            for d in c['diagnostics']:
                if d.get('full_generator_reconstruction_expected') and d['generator_reconstruction_max_error']>1e-10:raise ValueError('Leaf reconstruction invalid')
                if d['solver'] and (not d['solver']['numerical_optimality_checked'] or d['solver']['primal_dual_gap']>2e-6 or d['solver']['stationarity']>2e-6):raise ValueError('Invalid numerical LP certificate')
        if r['steps']==1:
            target=((data['fit_y'][:,1]-data['fit_x'][:,23])/model.units[1])[:,None] if model.residual else data['fit_y']/model.units
            for j,h in enumerate(model.heads):
                D=model._design(data['fit_x'],h);d=selected['diagnostics'][j]
                if model.dictionary!='linear':
                    support=D[:,1:].mean(0)
                    if not ((support>0)&(support<1)).all() or d['rule_count']!=len(h['rules']):raise ValueError('FIT rule support mismatch')
                    if d['multi_field_rule_count']!=sum(len(rule)>=2 for rule in h['rules']):raise ValueError('Rule field count mismatch')
                    if model.dictionary=='interaction' and any(len(rule)<2 for rule in h['rules']):raise ValueError('Not multi-field-only')
                    if model.fixed_coefficients:
                        forest=np.mean([t.predict(data['fit_x'][:,:22]) for t in h['trees']],axis=0)
                        if np.max(np.abs(D@h['coef']-forest))>1e-10:raise ValueError('Saved fixed generator mismatch')
                if h['solver']:
                    primal=float(np.mean(np.abs(D@h['coef']-target[:,j]))+.001*np.abs(h['coef'][1:]).sum())
                    if abs(primal-h['solver']['primal_objective'])>1e-9 or abs(primal-d['solver']['primal_objective'])>1e-9:raise ValueError('Saved LP objective differs')
        curve_rows.append(dict(id=r['id'],first=curves[0],selected=selected,last=curves[-1],
            complete_curves_sha256=sha(folder/'CURVES.json'),complete_stages_sha256=sha(folder/'STAGES.json'),
            private_rules_coefficients_not_copied=True))
    evidence.append(dict(id=r['id'],stage=r['stage'],fold=r['fold'],steps=r['steps'],source_data_model_prediction_hashes_valid=True,
        saved_inference_exact=True,selected_FIT_metric_valid=True,recomputed_metrics=actual,result_sha256=sha(path),curves_sha256=sha(folder/'CURVES.json')))
expected_inner=len(session['grammar'])*3;expected_outer=len({f"{c['config']['id']}_{c['fold']}" for c in frozen['selected']})
if len(evidence)!=expected_inner+expected_outer:raise ValueError('Partial batch')
outer=read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    if any(abs(outer_values[row['job_id']][k]-row['metrics'][k])>1e-10 for k in row['metrics']):raise ValueError('Outer metrics differ')
controls=[];paired=[]
names=('R_leaf_fixed_time','R_leaf_joint_time','R_path_joint_time','R_interaction_joint_time','R_linear_time','R_path_direct')
for fold in ('dev0','dev1','dev2'):
    for now,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
        a=phase/'results'/f'inner_{now}_{fold}';b=ROOT/'score_supervision_v6/results'/f'inner_{old}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps']:raise ValueError('Historical forest differs')
        controls.append(dict(current=a.name,actual_prior=b.name,predictions_IDs_steps_exact=True))
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    a=read(phase/'results'/f'inner_R_leaf_fixed_time_{fold}'/'CURVES.json');b=read(phase/'results'/f'inner_R_leaf_joint_time_{fold}'/'CURVES.json')
    if a[0]['training']!=b[0]['training'] or a[0]['selection']!=b[0]['selection']:raise ValueError('Paired initial state differs')
    da,db=a[1]['diagnostics'][0],b[1]['diagnostics'][0]
    if da['dictionary_sha256']!=db['dictionary_sha256'] or da['generator_MAE']!=db['generator_MAE']:raise ValueError('Paired actual rule dictionary differs')
    paired.append(dict(fold=fold,same_inner_rule_dictionary_and_generator_function_exact=True,
        joint_minus_fixed_generator_completed_FIT=b[1]['training']['score']-a[1]['training']['score'],
        joint_minus_fixed_generator_completed_selection=b[1]['selection']['score']-a[1]['selection']['score'],
        joint_minus_fixed_selected_outer=rows[names[1]]['metrics']['score']-rows[names[0]]['metrics']['score'],
        inner_joint_rule_diagnostics=db,selected_steps={n:rows[n]['steps'] for n in names},
        deltas_vs_actual_strong_parent={n:rows[n]['delta_vs_actual_previous_winner'] for n in names}))
replay=read(phase/'POLICY_REPLAY.json')
rp=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_complete_curves_and_solve_events_read=True,rows=curve_rows,private_model_rules_weights_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_independent_local_review',all_checks_passed=True,
    completed_unique_jobs=len(evidence),inner_jobs=expected_inner,outer_jobs=expected_outer,failed_jobs=0,evidence=evidence,
    actual_historical_controls=controls,paired_comparisons=paired,winner_aggregates=outer['aggregates'],policy_replay=rp,
    scientific_promotion=False,promotion_requires_root_interpretation=True,official_score_used=False,new_submission_created=False,
    reused_development_folds=True,original689_not_exploration_reward=True,finite_related_replay_not_proven_policy_uplift=True,noise_floor_calibrated=False))
write(phase/'reviewed_jobs.json',dict(reviewed=[dict(job=r['id'],result_sha256=r['result_sha256']) for r in evidence],complete_source_bound_review=True))
print(dict(reviewed=len(evidence),paired=paired,winner_aggregates=outer['aggregates']))
