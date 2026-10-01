"""Independent complete-artifact inference, likelihood, score and curve audit."""
import importlib
import pickle
import sys
import numpy as np
import torch
from scipy.special import ndtr
from common import ROOT,read,write,sha,metric,offline
phase=ROOT/'distribution_origin_v16'
if not (phase/'REPORT.json').exists():raise RuntimeError('Require complete finite stage before outer truth')
gate=read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['query_truth_not_opened']:raise ValueError('Pre-truth gate required')
session=read(phase/'SESSION.json');frozen=read(phase/'OUTER_FREEZE.json')
for name,digest in session['sources'].items():
    if sha(phase/'snapshot'/name)!=digest:raise ValueError('Frozen source changed')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Controller changed')
sys.path.insert(0,str(phase/'snapshot'))
flow=importlib.import_module('flow_model');importlib.import_module('honest_model');offline()
evidence=[];curves_read=[];outer_values={}
for path in sorted((phase/'results').glob('*/RESULT.json')):
    result=read(path);job=read(phase/'jobs'/(result['id']+'.json'));folder=path.parent
    if result['sources']!=session['sources'] or job['sources']!=session['sources']:raise ValueError('Source differs')
    if job['config']!=result['config'] or job['seed']!=session['seed']:raise ValueError('Config/seed differs')
    if sha(job['data'])!=result['data_sha256'] or job['data_sha256']!=result['data_sha256']:raise ValueError('Data changed')
    for filename,key in [('prediction.npz','prediction_sha256'),('model.pkl','model_sha256')]:
        if sha(folder/filename)!=result[key]:raise ValueError('Artifact changed')
    data=dict(np.load(job['data'],allow_pickle=False));pred=dict(np.load(folder/'prediction.npz',allow_pickle=False))
    if not np.array_equal(pred['query_ids'],data['query_ids']) or set(data['fit_ids'])&set(data['query_ids']):raise ValueError('Identity boundary')
    model=pickle.loads((folder/'model.pkl').read_bytes())
    if not np.array_equal(model.predict(data['query_x']),pred['prediction']):raise ValueError('Saved inference differs')
    curves=read(folder/'CURVES.json');chosen=next(c for c in curves if c['step']==result['steps'])
    actual_fit=metric(data['fit_y'],model.predict(data['fit_x']))
    if any(abs(actual_fit[k]-chosen['training'][k])>1e-9 for k in actual_fit):raise ValueError('Selected FIT curve differs')
    if result['stage']=='inner':
        actual=metric(data['selection_y'],pred['prediction'])
        if any(abs(actual[k]-result['metrics'][k])>1e-10 or abs(actual[k]-chosen['selection'][k])>1e-10 for k in actual):raise ValueError('Inner metrics differ')
        if result['config']['method']=='conditional_density' and chosen['selection']['score']!=max(c['selection']['score'] for c in curves):raise ValueError('Owninner checkpoint selection')
    else:
        if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer query truth field')
        if not any(c['config']==result['config'] and c['steps']==result['steps'] and c['fold']==result['fold'] for c in frozen['selected']):raise ValueError('Unfrozen outer')
        ref=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{result['fold']}.npz"
        if sha(ref)!=session['metrics_only_sha256'][result['fold']]:raise ValueError('Metric source changed')
        truth=dict(np.load(ref,allow_pickle=False))
        if not np.array_equal(truth['ids'],pred['query_ids']):raise ValueError('Metric identity')
        actual=metric(truth['y'],pred['prediction']);outer_values[result['id']]=actual
    if result['config']['method']=='t2_control':
        parent=data['parent_prediction'] if result['stage']=='inner' else truth['parent']
        if not np.array_equal(pred['prediction'],parent):raise ValueError('Actual T2 control differs')
    if result['config']['method']=='conditional_density':
        for row in curves:
            diag=row['diagnostics']
            if not np.isfinite(row['fit_NLL_original_unit']) or diag['minimum_scale']<flow.MIN_SCALE:raise ValueError('Likelihood/scale invalid')
            if result['config']['shape']!='gaussian' and any(diag[k]<=0 for k in ('minimum_width','minimum_height','minimum_derivative')):raise ValueError('Spline positivity')
        if result['config']['origin']=='residual':
            if not all(c['original_Iron_exact'] for c in curves) or not np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]):raise ValueError('Residual Iron changed')
        else:
            changed=data['query_x'].copy();changed[:,22:]=np.nan
            if not np.array_equal(model.predict(changed),pred['prediction']):raise ValueError('Direct used parent')
        with torch.no_grad():
            z=model.standardizer.transform(data['fit_x'][:,:22])
            base=torch.tensor(data['fit_x'][:,22:],dtype=flow.DTYPE) if model.residual else None
            coordinate,jac=model._coordinate(data['fit_y'],base)
            saved_nll=float(model.net.nll(z,coordinate,jac).mean())
            if abs(saved_nll-chosen['fit_NLL_original_unit'])>1e-10:raise ValueError('Saved likelihood differs from selected curve')
            median=model.net.median(z);latent,_=model.net.latent_and_logjac(z,median)
            if float(latent.abs().max())>1e-9:raise ValueError('Saved conditional median CDF differs')
            diagnostic=None
            if result['stage']=='inner':
                qz=model.standardizer.transform(data['query_x'][:,:22])
                qb=torch.tensor(data['query_x'][:,22:],dtype=flow.DTYPE) if model.residual else None
                qc,qj=model._coordinate(data['selection_y'],qb)
                qnll=float(model.net.nll(qz,qc,qj).mean())
                if abs(qnll-chosen['selection_NLL_original_unit'])>1e-10:raise ValueError('Selected diagnostic NLL differs')
                qlatent,_=model.net.latent_and_logjac(qz,qc);pit=ndtr(qlatent.numpy())
                diagnostic=dict(PIT_mean=float(pit.mean()),PIT_variance=float(pit.var()),
                    PIT_extreme_fraction=float(((pit<.05)|(pit>.95)).mean()),
                    diagnostic_only_not_reward_or_calibration=True)
        curves_read.append(dict(id=result['id'],first=curves[0],selected=chosen,last=curves[-1],
            full_curves_sha256=sha(folder/'CURVES.json'),saved_selected_NLL_valid=True,
            saved_median_CDF_half_valid=True,inner_PIT_diagnostic=diagnostic,private_weights_not_copied=True))
    evidence.append(dict(id=result['id'],stage=result['stage'],fold=result['fold'],steps=result['steps'],
        source_data_model_prediction_hashes_valid=True,saved_inference_exact=True,selected_FIT_curve_valid=True,
        recomputed_metrics=actual,result_sha256=sha(path),curves_sha256=sha(folder/'CURVES.json')))
expected_inner=len(session['grammar'])*3
expected_outer=len({f"{r['config']['id']}_{r['fold']}" for r in frozen['selected']})
if len(evidence)!=expected_inner+expected_outer:raise ValueError('Half batch is not complete')
outer=read(phase/'OUTER_REVIEW.json')
for row in outer['rows']:
    if any(abs(outer_values[row['job_id']][k]-row['metrics'][k])>1e-10 for k in row['metrics']):raise ValueError('Independent outer metric differs')
controls=[]
for fold in ('dev0','dev1','dev2'):
    for now,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
        a=phase/'results'/f'inner_{now}_{fold}';b=ROOT/'score_supervision_v6/results'/f'inner_{old}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps']:raise ValueError('Actual historical control differs')
        controls.append(dict(current=a.name,actual_prior=b.name,predictions_IDs_steps_exact=True))
paired=[]
for fold in ('dev0','dev1','dev2'):
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold};pairs=[]
    for a_name,b_name in [('F_gaussian_time','F_shared_spline_time'),('F_gaussian_time','F_conditional_spline_time'),('F_gaussian_direct','F_conditional_spline_direct')]:
        a=read(phase/'results'/f'inner_{a_name}_{fold}'/'CURVES.json');b=read(phase/'results'/f'inner_{b_name}_{fold}'/'CURVES.json')
        if any(abs(a[0][scope]['score']-b[0][scope]['score'])>1e-10 for scope in ('training','selection')):raise ValueError('Paired initial median differs')
        if abs(a[0]['fit_NLL_original_unit']-b[0]['fit_NLL_original_unit'])>1e-10:raise ValueError('Paired initial density differs')
        path=[]
        for ca,cb in zip(a,b):
            if ca['step']!=cb['step']:raise ValueError('Checkpoint budgets differ')
            path.append(dict(step=ca['step'],shape_minus_affine_FIT_score=cb['training']['score']-ca['training']['score'],
                shape_minus_affine_selection_score=cb['selection']['score']-ca['selection']['score'],
                shape_minus_affine_FIT_NLL=cb['fit_NLL_original_unit']-ca['fit_NLL_original_unit'],
                shape_minus_affine_selection_NLL=cb['selection_NLL_original_unit']-ca['selection_NLL_original_unit']))
        pairs.append(dict(affine=a_name,shape=b_name,initial_median_and_density_equal_within_1e10=True,
            shape_minus_affine_selected_outer=rows[b_name]['metrics']['score']-rows[a_name]['metrics']['score'],matched_checkpoint_path=path))
    paired.append(dict(fold=fold,affine_shape_pairs=pairs,
        deltas_vs_actual_strong_parent={name:rows[name]['delta_vs_actual_previous_winner'] for name in ('F_gaussian_time','F_shared_spline_time','F_conditional_spline_time','F_gaussian_direct','F_conditional_spline_direct')},
        selected_steps={name:rows[name]['steps'] for name in rows}))
replay=read(phase/'POLICY_REPLAY.json')
replayed=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_complete_curves_read=True,rows=curves_read,private_model_weights_not_copied=True))
write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_independent_local_review',all_checks_passed=True,
    completed_unique_jobs=len(evidence),inner_jobs=expected_inner,outer_jobs=expected_outer,failed_jobs=0,
    evidence=evidence,actual_historical_controls=controls,paired_comparisons=paired,winner_aggregates=outer['aggregates'],
    policy_replay=replayed,scientific_promotion=False,promotion_requires_root_interpretation=True,
    official_score_used=False,new_submission_created=False,reused_development_folds=True,
    original689_not_exploration_reward=True,finite_related_replay_not_proven_policy_uplift=True,noise_floor_calibrated=False))
write(phase/'reviewed_jobs.json',dict(reviewed=[dict(job=r['id'],result_sha256=r['result_sha256']) for r in evidence],complete_source_bound_review=True))
print(dict(reviewed=len(evidence),paired=paired,winner_aggregates=outer['aggregates']))
