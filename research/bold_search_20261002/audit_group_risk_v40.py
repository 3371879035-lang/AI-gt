"""Independent artifact audit and nine prospectively fixed FIT trajectory checks."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,pickle,importlib,time,traceback
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import read,write,sha,metric,offline,identity
PHASE=ROOT/'group_risk_origin_v40'

def audit():
    if not (PHASE/'REPORT.json').exists() or not read(PHASE/'PRE_METRIC_GATE.json')['passed']:
        raise ValueError('Finite completion and blind artifact/control gate required')
    session=read(PHASE/'SESSION.json');freeze=read(PHASE/'OUTER_FREEZE.json')
    plan=read(PHASE/'AUDIT_PLAN.json');expected=plan['complete_inner_trajectory_jobs']
    if not plan['fixed_before_any_new_training'] or len(expected)!=9:raise ValueError('Prospective engineering replay plan')
    for name,digest in session['sources'].items():
        if sha(PHASE/'snapshot'/name)!=digest:raise ValueError('Frozen source differs')
    if sha(PHASE/'controller.py')!=session['controller_sha256']:raise ValueError('Controller differs')
    sys.path.insert(0,str(PHASE/'snapshot'))
    from router import create
    from primitives import fit_groups
    importlib.import_module('warm_model');importlib.import_module('group_model');importlib.import_module('honest_model')
    offline();evidence=[];curves_review=[];rebuild=[]
    for path in sorted((PHASE/'results').glob('*/RESULT.json')):
        r=read(path);folder=path.parent;job=read(PHASE/'jobs'/(r['id']+'.json'))
        if r['sources']!=session['sources'] or job['sources']!=session['sources'] or r['config']!=job['config'] or job['seed']!=session['seed']:
            raise ValueError('Job binding differs')
        if sha(job['data'])!=r['data_sha256'] or job['data_sha256']!=r['data_sha256']:raise ValueError('Data changed')
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stages_sha256')]:
            if sha(folder/name)!=r[key]:raise ValueError('Artifact hash differs')
        data=dict(np.load(job['data'],allow_pickle=False));pred=dict(np.load(folder/'prediction.npz',allow_pickle=False))
        if set(data['fit_ids'])&set(data['query_ids']) or not np.array_equal(pred['query_ids'],data['query_ids']):raise ValueError('FIT/query role mismatch')
        m=pickle.loads((folder/'model.pkl').read_bytes());curves=read(folder/'CURVES.json');stages=read(folder/'STAGES.json')
        chosen=next(row for row in curves if row['step']==r['steps'])
        if not np.array_equal(m.predict(data['query_x']),pred['prediction']):raise ValueError('Saved inference differs')
        fit_prediction=m.predict(data['fit_x']);train=metric(data['fit_y'],fit_prediction)
        if any(abs(train[k]-chosen['training'][k])>1e-9 for k in train):raise ValueError('Selected FIT metric differs')
        if r['stage']=='inner':
            actual=metric(data['selection_y'],pred['prediction'])
            if any(abs(actual[k]-r['metrics'][k])>1e-10 or abs(actual[k]-chosen['selection'][k])>1e-10 for k in actual):raise ValueError('Selected inner metric differs')
        else:
            if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Query labels in worker data')
            if not any(c['config']==r['config'] and c['fold']==r['fold'] and c['steps']==r['steps'] for c in freeze['selected']):raise ValueError('Unfrozen refit')
            truth_path=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
            if sha(truth_path)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric-only reference changed')
            truth=dict(np.load(truth_path,allow_pickle=False))
            if not np.array_equal(truth['ids'],pred['query_ids']):raise ValueError('Metric-only IDs differ')
            actual=metric(truth['y'],pred['prediction'])
        if r['config']['method'] in ('warm_t2','group_risk'):
            if sha(job['context'])!=job['context_sha256']:raise ValueError('Capsule changed')
            cap=torch.load(job['context'],map_location='cpu',weights_only=True)
            if cap['audit_binding']['data_sha256']!=job['data_sha256'] or cap['parent_identity']!=m.capsule['parent_identity']:raise ValueError('Own-FIT capsule binding changed')
            for ref,checkpoint in zip(m.references,cap['experts']):
                for key,value in checkpoint['state_dict'].items():
                    now=ref.log_center if key=='log_center' else ref.par(key)
                    if not torch.equal(now.detach(),value):raise ValueError('Frozen reference modified')
                if not np.array_equal(ref.center,np.asarray(checkpoint['center'],float)) or not np.array_equal(ref.scale,np.asarray(checkpoint['scale'],float)):raise ValueError('Frozen normalization modified')
            if not np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]):raise ValueError('Old Iron changed')
        if r['config']['method']=='group_risk':
            values,indices=fit_groups(data['fit_x'])
            if not np.array_equal(values,m.group_values) or m.group_state.groups!=len(values):raise ValueError('Groups not actual FIT spout')
            count=int(r['steps'])*int(np.ceil(len(indices)/256))
            if m.group_state.updates!=count or chosen['group_risk']['adversary_updates']!=count:raise ValueError('Selected adversary state exposure differs')
            probability=m.group_state.probabilities()
            if probability.requires_grad or abs(float(probability.sum())-1)>1e-12 or not torch.isfinite(probability).all():raise ValueError('Invalid detached adversary simplex')
            errors=abs(data['fit_y'][:,1]-fit_prediction[:,1])/data['fit_y'][:,1].mean()
            losses=[float(errors[indices.numpy()==i].mean()) for i in range(len(values))]
            group=chosen['group_risk']
            checks={'mean_group_loss':float(np.mean(losses)),'max_group_loss':float(max(losses)),
                'max_probability':float(probability.max()),'probability_entropy':float(-torch.special.xlogy(probability,probability).sum())}
            if any(abs(group[k]-v)>1e-12 for k,v in checks.items()):raise ValueError('Selected FIT group statistics differ')
            trained_steps=r['config']['max_steps'] if r['stage']=='inner' else r['steps']
            if len(stages)!=int(trained_steps)*int(np.ceil(len(indices)/256)) or any(not event['adversary_detached'] or not event['absent_group_has_no_loss_update'] for event in stages):raise ValueError('Adversary event protocol invalid')
            before=m.group_state.log_weights.clone();m.predict(data['query_x'])
            if not torch.equal(before,m.group_state.log_weights):raise ValueError('Query inference updates risk state')
            if r['id'] in expected:
                fresh=create(r['config']);fresh.bind_context(job['context'],job['context_sha256'])
                h=fresh.fit(data['fit_x'],data['fit_y'],selection=(data['query_x'],data['selection_y']),seed=job['seed'])
                if h['curves']!=curves or h['stages']!=stages or h['steps']!=r['steps']:raise ValueError('Fixed full FIT replay differs')
                for key,value in fresh.models.state_dict().items():
                    if not torch.equal(value,m.models.state_dict()[key]):raise ValueError('Fixed replay tensors differ')
                if not torch.equal(fresh.group_state.log_weights,m.group_state.log_weights) or fresh.group_state.updates!=m.group_state.updates:raise ValueError('Fixed replay selected adversary differs')
                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay inference differs')
                rebuild.append(dict(job=r['id'],full_FIT_curves_events_tensors_adversary_prediction_exact=True))
            if r['stage']=='inner':
                curves_review.append(dict(job=r['id'],kind=r['config']['kind'],risk=r['config']['risk'],
                    selected=chosen,first=curves[0],last=curves[-1],complete_curve_sha256=r['curves_sha256'],
                    selected_adversary_and_real_FIT_group_statistics_exact=True,private_states_not_copied=True))
        evidence.append(dict(job=r['id'],fold=r['fold'],stage=r['stage'],steps=r['steps'],
            all_artifact_hashes_saved_inference_and_metrics_valid=True,recomputed_metrics=actual,
            result_sha256=sha(path),curves_sha256=r['curves_sha256'],stages_sha256=r['stages_sha256']))
        print('audited '+r['id'],flush=True)
    if len(rebuild)!=9:raise ValueError('Nine planned full trajectory checks incomplete')
    outer=read(PHASE/'OUTER_REVIEW.json');lookup={r['job']:r for r in evidence}
    for row in outer['rows']:
        if any(abs(lookup[row['job_id']]['recomputed_metrics'][k]-row['metrics'][k])>1e-10 for k in row['metrics']):raise ValueError('Outer report metric differs')
    write(PHASE/'AUDIT_EVIDENCE.json',dict(passed=True,unique_artifacts=len(evidence),evidence=evidence,
        all_selected_FIT_group_risk_states_checked=True,fixed_complete_inner_trajectory_rebuilds=rebuild,
        nine_trajectories_fixed_before_training=True,not_all_NN_trajectories_rebuilt=True,
        private_states_models_capsules_not_published=True,original689_closed=True))
    write(PHASE/'REPRESENTATIVE_CURVES_REVIEW.json',dict(audit_checked_curves=curves_review,
        interpretation_pending_root=True,private_parameter_states_absent=True))
    return dict(passed=True,artifacts=len(evidence),full_trajectory_replays=9)

if __name__=='__main__':
    # Capture real process identity while this process is still alive, before work.
    write(PHASE/'AUDIT_DRIVER.json',dict(identity=identity(os.getpid()),source_sha256=sha(__file__),identity_written_before_work=True))
    start=time.monotonic()
    try:
        value=audit()
        write(PHASE/'AUDIT_COMPLETED.json',dict(**value,seconds=time.monotonic()-start,audit_source_sha256=sha(__file__)))
        print(value,flush=True)
    except Exception:
        write(PHASE/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc(),seconds=time.monotonic()-start))
        raise
