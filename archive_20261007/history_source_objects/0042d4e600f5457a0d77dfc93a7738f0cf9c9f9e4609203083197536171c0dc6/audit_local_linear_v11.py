"""Independent source-bound metric/curve audit, excluding private fitted vectors."""
import collections
import importlib
import pickle
import sys
import numpy as np
from common import ROOT, read, write, sha, metric, offline

phase=ROOT/'local_linear_origin_v11'
if not (phase/'REPORT.json').exists():raise RuntimeError('Do not inspect outer truth before completion')
session=read(phase/'SESSION.json');frozen=read(phase/'OUTER_FREEZE.json')
for name,digest in session['sources'].items():
    if sha(phase/'snapshot'/name)!=digest:raise ValueError('Snapshot changed')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Controller changed')
sys.path.insert(0,str(phase/'snapshot'))
importlib.import_module('llf_model');importlib.import_module('honest_model')
offline()
evidence=[];curve_rows=[];outer_values={}
for path in sorted((phase/'results').glob('*/RESULT.json')):
    result=read(path);job=read(phase/'jobs'/(result['id']+'.json'))
    folder=path.parent
    if result['sources']!=session['sources'] or job['sources']!=session['sources']:raise ValueError('Job source mismatch')
    if job['config']!=result['config'] or job['seed']!=session['seed']:raise ValueError('Recorded config/seed differs')
    if sha(job['data'])!=result['data_sha256'] or job['data_sha256']!=result['data_sha256']:raise ValueError('Job data mismatch')
    for name,key in [('prediction.npz','prediction_sha256'),('model.pkl','model_sha256')]:
        if sha(folder/name)!=result[key]:raise ValueError('Artifact hash mismatch')
    data=dict(np.load(job['data'],allow_pickle=False))
    pred=dict(np.load(folder/'prediction.npz',allow_pickle=False))
    if not np.array_equal(pred['query_ids'],data['query_ids']):raise ValueError('IDs changed')
    if set(data['fit_ids'])&set(data['query_ids']):raise ValueError('FIT/query overlap')
    model=pickle.loads((folder/'model.pkl').read_bytes())
    if not np.array_equal(model.predict(data['query_x']),pred['prediction']):raise ValueError('Saved inference changed')
    curves=read(folder/'CURVES.json')
    chosen=next(c for c in curves if c['step']==result['steps'])
    train=metric(data['fit_y'],model.predict(data['fit_x']))
    if any(abs(train[k]-chosen['training'][k])>1e-9 for k in train):raise ValueError('Selected FIT curve differs')
    if result['stage']=='inner':
        actual=metric(data['selection_y'],pred['prediction'])
        if any(abs(actual[k]-result['metrics'][k])>1e-10 or abs(actual[k]-chosen['selection'][k])>1e-10 for k in actual):raise ValueError('Inner metric mismatch')
    else:
        if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer worker contains truth')
        if not any(c['config']==result['config'] and c['steps']==result['steps'] and c['fold']==result['fold'] for c in frozen['selected']):raise ValueError('Unfrozen refit')
        ref_path=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{result['fold']}.npz"
        if sha(ref_path)!=session['metrics_only_sha256'][result['fold']]:raise ValueError('Outer metric truth changed')
        truth=dict(np.load(ref_path,allow_pickle=False))
        if not np.array_equal(truth['ids'],pred['query_ids']):raise ValueError('Outer truth IDs differ')
        actual=metric(truth['y'],pred['prediction']);outer_values[result['id']]=actual
    if result['config']['method']=='t2_control':
        parent=data['parent_prediction'] if result['stage']=='inner' else truth['parent']
        if not np.array_equal(pred['prediction'],parent):raise ValueError('Actual T2 control differs')
    row=dict(id=result['id'],stage=result['stage'],fold=result['fold'],steps=result['steps'],
             sources_data_model_prediction_valid=True,save_load_query_exact=True,
             selected_FIT_curve_valid=True,recomputed_metrics=actual,
             result_sha256=sha(path),curves_sha256=sha(folder/'CURVES.json'))
    evidence.append(row)
    if result['config']['method']=='local_linear_forest':
        if not all(diag['all_objective_nonincrease'] for c in curves for key in ('fit_diagnostics','selection_diagnostics') if key in c for diag in c[key]['local_fits']):
            raise ValueError('Finite local objective did not descend')
        curve_rows.append(dict(id=result['id'],origin=result['config']['origin'],
            estimator=result['config']['estimator'],loss=result['config']['loss'],
            selected=chosen,first=curves[0],last=curves[-1],complete_curve_sha256=sha(folder/'CURVES.json'),
            private_FIT_memory_not_copied=True))
if len(evidence)!=44:raise ValueError('Expected actual complete44 jobs')
outer=read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    actual=outer_values[row['job_id']]
    if any(abs(actual[k]-row['metrics'][k])>1e-10 for k in actual):raise ValueError('Controller outer metric mismatch')
controls=[]
for fold in ('dev0','dev1','dev2'):
    for now,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
        a=phase/'results'/f'inner_{now}_{fold}'
        b=ROOT/'score_supervision_v6/results'/f'inner_{old}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps']:raise ValueError('Actual old forest control changed')
        controls.append(dict(current=a.name,prior=b.name,values_IDs_steps_exact=True))
paired=[]
for fold in ('dev0','dev1','dev2'):
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    curves={name:read(phase/'results'/f'inner_{name}_{fold}'/'CURVES.json') for name in ('L_time_mean','L_time_linear_L2','L_time_smooth')}
    curve_pairs=[]
    for mean,linear,smooth in zip(curves['L_time_mean'],curves['L_time_linear_L2'],curves['L_time_smooth']):
        if mean['step']!=linear['step'] or mean['step']!=smooth['step']:raise ValueError('Paired path checkpoints differ')
        for key in ('fit_diagnostics','selection_diagnostics'):
            for a,b in zip(mean[key]['local_fits'],linear[key]['local_fits']):
                if a['mean_support']!=b['mean_support'] or a['mean_effective_support']!=b['mean_effective_support']:
                    raise ValueError('Paired actual kernel support summaries changed')
        curve_pairs.append(dict(step=mean['step'],linear_minus_mean_FIT=linear['training']['score']-mean['training']['score'],
             linear_minus_mean_selection=linear['selection']['score']-mean['selection']['score'],
             smooth_minus_mean_FIT=smooth['training']['score']-mean['training']['score'],
             smooth_minus_mean_selection=smooth['selection']['score']-mean['selection']['score'],
             actual_kernel_support_summaries_exact=True))
    paired.append(dict(fold=fold,linear_vs_mean_selected_outer=rows['L_time_linear_L2']['metrics']['score']-rows['L_time_mean']['metrics']['score'],
        mean_vs_actual_strong_parent=rows['L_time_mean']['delta_vs_actual_previous_winner'],
        direct_vs_actual_strong_parent=rows['L_direct_L2']['delta_vs_actual_previous_winner'],
        residual_steps={k:rows[k]['steps'] for k in ('L_time_mean','L_time_linear_L2','L_time_smooth','L_dual_smooth')},
        fixed_checkpoint_pairs=curve_pairs))
replay=read(phase/'POLICY_REPLAY.json')
replayed=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_model_curves_read=True,curve_rows=curve_rows,private_model_weights_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_local_diagnostic_no_new_promotion',all_checks_passed=True,completed_unique_jobs=44,inner_jobs=24,outer_jobs=20,failed_jobs=0,
    evidence=evidence,historical_magnitude_controls=controls,paired_comparisons=paired,
    winner_aggregates=outer['aggregates'],policy_replay=replayed,
    scientific_promotion=False,new_submission_created=False,official_score_used=False,
    causal_findings=['Query-centered local slopes really affect nonzero checkpoints but improve FIT while selection chooses zero in all slope residual branches.',
                    'Constant mean versus local slopes is a matched kernel control; do not credit any weighted-mean gain to slopes.',
                    'Direct local forest slopes are below actual strong T2/magnitude controls, not just a small train/selection issue.',
                    'Finite smooth-L1 objectives descend, but finite stationarity remains nonzero; no exact L1/convergence claim.',
                    'Stop unchanged local-slope recipes; any next line must alter substantive learning origin or supervision.'],
    reused_development_folds=True,original_689_not_exploration_reward=True,finite_related_replay_not_proven_policy_uplift=True,noise_floor_calibrated=False,
    private_FIT_memory_not_published=True,finite_IRLS_not_exact_L1=True))
write(phase/'reviewed_jobs.json',dict(reviewed=[dict(job=r['id'],result_sha256=r['result_sha256']) for r in evidence],complete_source_bound_review=True))
print(dict(reviewed=44,paired=paired,official_score_used=False,scientific_promotion=False))
