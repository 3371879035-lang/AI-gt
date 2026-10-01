"""Root-independent artifact, curve, control and paired-risk review after freeze."""
import importlib
import pickle
import sys
import numpy as np
import torch
from common import ROOT,read,write,sha,metric,offline

phase=ROOT/'adaptive_origin_v14'
if not (phase/'REPORT.json').exists():raise RuntimeError('Only review a completed finite phase')
gate=read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['six_actual_V12_neural_controls_full_curves_exact']:
    raise ValueError('Pre-truth actual historical gate missing')
if not gate['six_actual_V13_SAM_numerical_trajectories_exact']:
    raise ValueError('Actual SAM numerical control gate missing')
session=read(phase/'SESSION.json');frozen=read(phase/'OUTER_FREEZE.json')
for name,digest in session['sources'].items():
    if sha(phase/'snapshot'/name)!=digest:raise ValueError('Changed frozen source')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Changed controller')
sys.path.insert(0,str(phase/'snapshot'))
for module in ('warm_model','risk_model','adaptive_model','honest_model'):importlib.import_module(module)
offline()
evidence=[];curves_summary=[];outer_values={};inner_values={}
for path in sorted((phase/'results').glob('*/RESULT.json')):
    result=read(path);folder=path.parent;job=read(phase/'jobs'/(result['id']+'.json'))
    if result['sources']!=session['sources'] or job['sources']!=session['sources']:
        raise ValueError('Source identity differs')
    if result['config']!=job['config'] or job['seed']!=session['seed']:
        raise ValueError('Config/seed differs')
    if sha(job['data'])!=result['data_sha256'] or job['data_sha256']!=result['data_sha256']:
        raise ValueError('Data changed')
    for name,key in [('prediction.npz','prediction_sha256'),('model.pkl','model_sha256')]:
        if sha(folder/name)!=result[key]:raise ValueError('Artifact changed')
    data=dict(np.load(job['data'],allow_pickle=False));pred=dict(np.load(folder/'prediction.npz',allow_pickle=False))
    if not np.array_equal(pred['query_ids'],data['query_ids']) or set(data['fit_ids'])&set(data['query_ids']):
        raise ValueError('True FIT/query ID pairing differs')
    model=pickle.loads((folder/'model.pkl').read_bytes())
    if not np.array_equal(model.predict(data['query_x']),pred['prediction']):raise ValueError('Saved inference differs')
    curves=read(folder/'CURVES.json');chosen=next(c for c in curves if c['step']==result['steps'])
    FIT=metric(data['fit_y'],model.predict(data['fit_x']))
    if any(abs(FIT[k]-chosen['training'][k])>1e-9 for k in FIT):raise ValueError('Actual selected FIT curve differs')
    if result['stage']=='inner':
        actual=metric(data['selection_y'],pred['prediction'])
        if any(abs(actual[k]-result['metrics'][k])>1e-10 or abs(actual[k]-chosen['selection'][k])>1e-10 for k in actual):
            raise ValueError('Actual selected inner metric differs')
        inner_values[result['id']]=actual
    else:
        if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:
            raise ValueError('Outer worker input includes truth')
        if not any(c['config']==result['config'] and c['steps']==result['steps'] and c['fold']==result['fold'] for c in frozen['selected']):
            raise ValueError('Refit was not fixed before metrics')
        metric_path=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{result['fold']}.npz"
        if sha(metric_path)!=session['metrics_only_sha256'][result['fold']]:raise ValueError('Metric-only source changed')
        truth=dict(np.load(metric_path,allow_pickle=False))
        if not np.array_equal(truth['ids'],pred['query_ids']):raise ValueError('Metric IDs differ')
        actual=metric(truth['y'],pred['prediction']);outer_values[result['id']]=actual
    if result['config']['method']=='t2_control':
        parent=data['parent_prediction'] if result['stage']=='inner' else truth['parent']
        if not np.array_equal(pred['prediction'],parent):raise ValueError('Actual T2 control differs')
    if result['config']['method'] in ('warm_t2','risk_t2','adaptive_t2'):
        if sha(job['context'])!=job['context_sha256']:raise ValueError('Capsule changed')
        capsule=torch.load(job['context'],map_location='cpu',weights_only=True)
        if capsule['audit_binding']['data_sha256']!=job['data_sha256'] or model.capsule['parent_identity']!=capsule['parent_identity']:
            raise ValueError('Wrong own-FIT context')
        if not np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]):raise ValueError('Old Iron changed')
        if not curves[0]['exact_start_function_preserved'] or curves[0]['mean_expert_delta_RMS']!=0:
            raise ValueError('Initial neural functions differ')
        for ref,checkpoint in zip(model.references,capsule['experts']):
            for key,value in checkpoint['state_dict'].items():
                now=ref.log_center if key=='log_center' else ref.par(key)
                if not torch.equal(now.detach(),value):raise ValueError('Frozen references changed')
        if result['config']['method'] in ('risk_t2','adaptive_t2'):
            if any(not c.get('all_perturbations_restored_exact',True) for c in curves):
                raise ValueError('Perturbation restore incomplete')
            multiplier=1 if result['config']['risk'] in ('sam','asam') else 2
            batches=(len(data['fit_x'])+255)//256
            for curve in curves:
                if curve['cumulative_optimizer_updates']!=curve['step']*batches*multiplier or curve['cumulative_FIT_forward_backward_passes']!=curve['step']*batches*2:
                    raise ValueError('Actual update/exposure counters differ')
        curves_summary.append(dict(id=result['id'],kind=result['config']['kind'],
                 risk=result['config'].get('risk','ordinary'),first=curves[0],selected=chosen,last=curves[-1],
                 full_curve_sha256=sha(folder/'CURVES.json'),
                 all_complete_curves_read=True,frozen_reference_states_exact=True,
                 private_parameter_states_not_copied=True))
    evidence.append(dict(id=result['id'],stage=result['stage'],fold=result['fold'],steps=result['steps'],
             source_data_model_prediction_hashes_valid=True,saved_model_exact=True,
             recomputed_metrics=actual,result_sha256=sha(path),curves_sha256=sha(folder/'CURVES.json')))
if len(inner_values)!=30 or len(outer_values)!=gate['unique_blind_refits']:
    raise ValueError('Incomplete scientific phase')
outer=read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    actual=outer_values[row['job_id']]
    if any(abs(actual[k]-row['metrics'][k])>1e-10 for k in actual):raise ValueError('Outer report metric differs')
controls=[]
for fold in ('dev0','dev1','dev2'):
    for name in ('N_continue','N_field_expand'):
        a=phase/'results'/f'inner_{name}_{fold}';b=ROOT/'function_origin_v12/results'/f'inner_{name}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps'] or read(a/'CURVES.json')!=read(b/'CURVES.json'):
            raise ValueError('Actual prior neural trajectory differs')
        controls.append(dict(current=a.name,actual_prior=b.name,prediction_ID_epoch_full_CURVES_exact=True))
for fold in ('dev0','dev1','dev2'):
    for name in ('S_continue','S_field_expand'):
        a=phase/'results'/f'inner_{name}_{fold}';b=ROOT/'neighborhood_origin_v13/results'/f'inner_{name}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        clean=lambda curves:[{k:v for k,v in c.items() if k!='epoch_optimizer_seconds'} for c in curves]
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps'] or clean(read(a/'CURVES.json'))!=clean(read(b/'CURVES.json')):
            raise ValueError('Actual prior SAM trajectory differs')
        controls.append(dict(current=a.name,actual_prior=b.name,prediction_ID_epoch_numerical_CURVES_exact=True,only_elapsed_timing_excluded=True))
paired=[]
for fold in ('dev0','dev1','dev2'):
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    roles=('N_continue','N_field_expand','S_continue','S_field_expand','A_continue','A_field_expand','A_hidden_block')
    values={role:rows[role]['metrics']['score'] for role in roles}
    paired.append(dict(fold=fold,
        adaptive_continue_vs_actual_SAM=values['A_continue']-values['S_continue'],
        adaptive_expand_vs_actual_SAM=values['A_field_expand']-values['S_field_expand'],
        adaptive_continue_vs_actual_ordinary=values['A_continue']-values['N_continue'],
        adaptive_expand_vs_actual_ordinary=values['A_field_expand']-values['N_field_expand'],
        adaptive_continue_vs_actual_strong_parent=rows['A_continue']['delta_vs_actual_previous_winner'],
        adaptive_expand_vs_actual_strong_parent=rows['A_field_expand']['delta_vs_actual_previous_winner'],
        adaptive_hidden_vs_actual_strong_parent=rows['A_hidden_block']['delta_vs_actual_previous_winner'],
        selected_epochs={k:rows[k]['steps'] for k in roles}))
replay=read(phase/'POLICY_REPLAY.json')
replayed=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),
               same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_complete_curves_read=True,rows=curves_summary,
         private_model_weights_not_copied=True,two_passes_not_equal_optimizer_updates_or_walltime=True))
write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_local_diagnostic',all_checks_passed=True,
    completed_unique_jobs=len(evidence),inner_jobs=len(inner_values),outer_jobs=len(outer_values),failed_jobs=0,
    evidence=evidence,actual_neural_controls=controls,paired_comparisons=paired,
    winner_aggregates=outer['aggregates'],policy_replay=replayed,
    scientific_promotion=False,new_submission_created=False,official_score_used=False,
    causal_findings=['Same own-FIT T2 starts and unchanged neural controls verified before metrics.',
         'Scale-conditioned ellipsoid contrasted with actual Euclidean SAM and ordinary training; not equal raw radius.',
         'Actual normalized radius checked; GELU/eta do not justify claiming all paper scale symmetries here.',
         'FIT curve is in-sample, reused dev folds are diagnostic, raw radius depends on parameterization.',
         'No external weight, original689, official score or query truth in the optimizer.'],
    reused_development_folds=True,original_689_not_exploration_reward=True,
    finite_related_replay_not_proven_policy_uplift=True,noise_floor_calibrated=False))
write(phase/'reviewed_jobs.json',dict(reviewed=[dict(job=r['id'],result_sha256=r['result_sha256']) for r in evidence],
                                    complete_source_bound_review=True))
print(dict(reviewed=len(evidence),paired=paired,winner_aggregates=outer['aggregates']))
