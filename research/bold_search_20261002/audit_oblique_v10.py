"""Independent source-bound metric/curve audit, excluding private fitted vectors."""
import collections
import importlib
import pickle
import sys
import numpy as np
from common import ROOT, read, write, sha, metric, offline

phase=ROOT/'oblique_origin_v10'
if not (phase/'REPORT.json').exists():raise RuntimeError('Do not inspect outer truth before completion')
session=read(phase/'SESSION.json');frozen=read(phase/'OUTER_FREEZE.json')
for name,digest in session['sources'].items():
    if sha(phase/'snapshot'/name)!=digest:raise ValueError('Snapshot changed')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Controller changed')
sys.path.insert(0,str(phase/'snapshot'))
importlib.import_module('oblique_model');importlib.import_module('honest_model')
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
    if result['config']['method']=='oblique_pursuit':
        trace=model.search_trace;counts=collections.Counter(e['event'] for e in trace)
        descending=[e for e in trace if e['event'] in ('ridge_born','direction_updated','pruned')]
        if not all(e['objective_after']<e['objective_before'] for e in descending):raise ValueError('Invalid accepted FIT update')
        curve_rows.append(dict(id=result['id'],method=result['config']['method'],kind=result['config']['kind'],mode=result['config']['mode'],
            selected=chosen,first=curves[0],last=curves[-1],actual_event_counts=dict(counts),
            all_accepted_updates_lower_declared_FIT_objective=True,
            selected_active_ridges=len(model.graph.nodes),max_direction_angle=max([e['angle_radians'] for e in trace if e['event']=='direction_updated'] or [0.]),
            directions_knots_coefficients_excluded_from_public_review=True))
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
    pair=dict(fold=fold,corrective_vs_stagewise=rows['P_learned_corrective']['metrics']['score']-rows['P_learned_stagewise']['metrics']['score'],
              corrective_vs_axis=rows['P_learned_corrective']['metrics']['score']-rows['P_axis_direct']['metrics']['score'],
              corrective_vs_fixed_PCA=rows['P_learned_corrective']['metrics']['score']-rows['P_fixed_pca_direct']['metrics']['score'],
              corrective_vs_actual_strong_parent=rows['P_learned_corrective']['delta_vs_actual_previous_winner'],
              residual_selected_steps=rows['P_T2_residual']['steps'])
    paired.append(pair)
replay=read(phase/'POLICY_REPLAY.json')
replayed=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_model_curves_read=True,curve_rows=curve_rows,private_model_weights_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_local_negative_no_new_promotion',all_checks_passed=True,completed_unique_jobs=44,inner_jobs=24,outer_jobs=20,failed_jobs=0,
    evidence=evidence,historical_magnitude_controls=controls,paired_comparisons=paired,
    winner_aggregates=outer['aggregates'],policy_replay=replayed,
    scientific_promotion=False,new_submission_created=False,official_score_used=False,
    causal_findings=['FIT-learned oblique directions/global correction beat weak fixed-direction controls, but not actual strong T2/magnitude parents.',
                    'All residual branches select step0, so old winner inheritance/fallback is not a new increment.',
                    'Accepted FIT direction/function updates are real and objective-decreasing; FIT decrease is not generalization evidence.',
                    'Do not increase failed knots, seeds or pursuit steps; next candidate should change a substantive mechanism.'],
    reused_development_folds=True,original_689_not_exploration_reward=True,finite_related_replay_not_proven_policy_uplift=True,noise_floor_calibrated=False,
    prior_objective_factor_repair_pre_training=True,private_directions_knots_coefficients_not_published=True))
write(phase/'reviewed_jobs.json',dict(reviewed=[dict(job=r['id'],result_sha256=r['result_sha256']) for r in evidence],complete_source_bound_review=True))
print(dict(reviewed=44,paired=paired,official_score_used=False,scientific_promotion=False))
