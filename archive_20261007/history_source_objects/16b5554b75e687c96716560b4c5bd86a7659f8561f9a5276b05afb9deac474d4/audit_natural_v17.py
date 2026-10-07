"""Independently audit complete natural-gradient artifacts and trajectories."""
import importlib
import pickle
import sys
import numpy as np
from common import ROOT,read,write,sha,metric,offline
phase=ROOT/'natural_origin_v17'
if not (phase/'REPORT.json').exists():raise RuntimeError('Require complete stage before truth')
gate=read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['query_truth_not_opened']:raise ValueError('Pre-truth gate required')
session=read(phase/'SESSION.json');frozen=read(phase/'OUTER_FREEZE.json')
for name,digest in session['sources'].items():
    if sha(phase/'snapshot'/name)!=digest:raise ValueError('Source changed')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Controller changed')
sys.path.insert(0,str(phase/'snapshot'));natural=importlib.import_module('natural_model');importlib.import_module('honest_model');offline()
evidence=[];curve_rows=[];outer_values={}
for path in sorted((phase/'results').glob('*/RESULT.json')):
    r=read(path);job=read(phase/'jobs'/(r['id']+'.json'));folder=path.parent
    if r['sources']!=session['sources'] or job['sources']!=session['sources'] or job['config']!=r['config'] or job['seed']!=session['seed']:raise ValueError('Source/config/seed mismatch')
    if sha(job['data'])!=r['data_sha256'] or job['data_sha256']!=r['data_sha256']:raise ValueError('Data changed')
    for filename,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(folder/filename)!=r[key]:raise ValueError('Artifact changed')
    data=dict(np.load(job['data'],allow_pickle=False));pred=dict(np.load(folder/'prediction.npz',allow_pickle=False))
    if not np.array_equal(pred['query_ids'],data['query_ids']) or set(data['fit_ids'])&set(data['query_ids']):raise ValueError('Identity boundary')
    model=pickle.loads((folder/'model.pkl').read_bytes())
    if not np.array_equal(model.predict(data['query_x']),pred['prediction']):raise ValueError('Saved prediction differs')
    curves=read(folder/'CURVES.json');selected=next(c for c in curves if c['step']==r['steps'])
    actual_fit=metric(data['fit_y'],model.predict(data['fit_x']))
    if any(abs(actual_fit[k]-selected['training'][k])>1e-9 for k in actual_fit):raise ValueError('Saved selected FIT metric differs')
    if r['stage']=='inner':
        actual=metric(data['selection_y'],pred['prediction'])
        if any(abs(actual[k]-r['metrics'][k])>1e-10 or abs(actual[k]-selected['selection'][k])>1e-10 for k in actual):raise ValueError('Inner metric differs')
        if r['config']['method']=='natural_distribution_boost' and selected['selection']['score']!=max(c['selection']['score'] for c in curves):raise ValueError('Owninner checkpoint selection')
    else:
        if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Query truth field')
        if not any(c['config']==r['config'] and c['steps']==r['steps'] and c['fold']==r['fold'] for c in frozen['selected']):raise ValueError('Unfrozen outer')
        ref=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
        if sha(ref)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric source')
        truth=dict(np.load(ref,allow_pickle=False))
        if not np.array_equal(truth['ids'],pred['query_ids']):raise ValueError('Metric IDs')
        actual=metric(truth['y'],pred['prediction']);outer_values[r['id']]=actual
    if r['config']['method']=='t2_control':
        parent=data['parent_prediction'] if r['stage']=='inner' else truth['parent']
        if not np.array_equal(pred['prediction'],parent):raise ValueError('T2 control differs')
    if r['config']['method']=='natural_distribution_boost':
        if sha(folder/'STAGES.json')!=r['stage_events_sha256']:raise ValueError('Stage trajectory changed')
        stages=read(folder/'STAGES.json')
        for s in stages:
            if s['accepted'] and not s['after']<s['before']:raise ValueError('Accepted nondecreasing FIT step')
            if not s['accepted'] and (s['alpha']!=0 or s['after']!=s['before']):raise ValueError('Rejected step changed state')
        if len(stages)!=(r['config']['max_steps'] if r['stage']=='inner' else r['steps']):raise ValueError('Finite stages incomplete')
        if r['config']['origin']=='residual':
            if not all(c['original_Iron_exact'] for c in curves) or not np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]):raise ValueError('Old Iron changed')
        else:
            altered=data['query_x'].copy();altered[:,22:]=np.nan
            if not np.array_equal(model.predict(altered),pred['prediction']):raise ValueError('Direct reads parent')
        theta=model._theta(model._features(data['fit_x']));target=model._target(data['fit_y'],data['fit_x'])
        nll=float((natural.score(theta,target,model.distribution)+np.log(model.units[1:2] if model.residual else model.units)).mean())
        if abs(nll-selected['fit_NLL_original_unit'])>1e-10:raise ValueError('Saved selected likelihood differs')
        selected_events=stages[:r['steps']]
        if len(model.stages)!=sum(s['accepted'] for s in selected_events):raise ValueError('Saved stage count differs')
        curve_rows.append(dict(id=r['id'],first=curves[0],selected=selected,last=curves[-1],
            complete_curves_sha256=sha(folder/'CURVES.json'),complete_stages_sha256=sha(folder/'STAGES.json'),
            stages_count=len(stages),accepted_count=sum(s['accepted'] for s in stages),rejected_count=sum(not s['accepted'] for s in stages),
            location_update_RMS_sum=sum(s['location_update_RMS'] for s in stages),scale_update_RMS_sum=sum(s['scale_update_RMS'] for s in stages),
            maximum_backtracking_trials=max([s['trials'] for s in stages] or [0]),private_weights_not_copied=True))
    evidence.append(dict(id=r['id'],stage=r['stage'],fold=r['fold'],steps=r['steps'],source_data_model_prediction_hashes_valid=True,
        saved_inference_exact=True,selected_FIT_curve_valid=True,recomputed_metrics=actual,result_sha256=sha(path),curves_sha256=sha(folder/'CURVES.json')))
expected_inner=len(session['grammar'])*3;expected_outer=len({f"{c['config']['id']}_{c['fold']}" for c in frozen['selected']})
if len(evidence)!=expected_inner+expected_outer:raise ValueError('Half batch not complete')
outer=read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    if any(abs(outer_values[row['job_id']][k]-row['metrics'][k])>1e-10 for k in row['metrics']):raise ValueError('Outer metric differs')
controls=[]
for fold in ('dev0','dev1','dev2'):
    for now,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
        a=phase/'results'/f'inner_{now}_{fold}';b=ROOT/'score_supervision_v6/results'/f'inner_{old}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps']:raise ValueError('Historical control differs')
        controls.append(dict(current=a.name,actual_prior=b.name,predictions_IDs_steps_exact=True))
paired=[]
names=('N_gaussian_natural_time','N_gaussian_ordinary_time','N_laplace_natural_time','N_gaussian_natural_direct','N_laplace_natural_direct')
for fold in ('dev0','dev1','dev2'):
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    a=read(phase/'results'/f'inner_N_gaussian_natural_time_{fold}'/'CURVES.json')
    b=read(phase/'results'/f'inner_N_gaussian_ordinary_time_{fold}'/'CURVES.json')
    if a[0]['training']!=b[0]['training'] or a[0]['selection']!=b[0]['selection'] or a[0]['fit_NLL_original_unit']!=b[0]['fit_NLL_original_unit']:raise ValueError('Paired initial functions differ')
    path=[dict(step=x['step'],natural_minus_ordinary_FIT=x['training']['score']-y['training']['score'],
        natural_minus_ordinary_selection=x['selection']['score']-y['selection']['score'],
        natural_minus_ordinary_FIT_NLL=x['fit_NLL_original_unit']-y['fit_NLL_original_unit']) for x,y in zip(a,b)]
    paired.append(dict(fold=fold,paired_initial_function_and_density_exact=True,
        natural_minus_ordinary_selected_outer=rows[names[0]]['metrics']['score']-rows[names[1]]['metrics']['score'],
        matched_checkpoint_path=path,deltas_vs_actual_strong_parent={n:rows[n]['delta_vs_actual_previous_winner'] for n in names},
        selected_steps={n:rows[n]['steps'] for n in rows}))
replay=read(phase/'POLICY_REPLAY.json')
rp=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_complete_curves_and_stages_read=True,rows=curve_rows,private_model_weights_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_independent_local_review',all_checks_passed=True,
    completed_unique_jobs=len(evidence),inner_jobs=expected_inner,outer_jobs=expected_outer,failed_jobs=0,evidence=evidence,
    actual_historical_controls=controls,paired_comparisons=paired,winner_aggregates=outer['aggregates'],policy_replay=rp,
    scientific_promotion=False,promotion_requires_root_interpretation=True,official_score_used=False,new_submission_created=False,
    reused_development_folds=True,original689_not_exploration_reward=True,finite_related_replay_not_proven_policy_uplift=True,noise_floor_calibrated=False))
write(phase/'reviewed_jobs.json',dict(reviewed=[dict(job=r['id'],result_sha256=r['result_sha256']) for r in evidence],complete_source_bound_review=True))
print(dict(reviewed=len(evidence),paired=paired,winner_aggregates=outer['aggregates']))
