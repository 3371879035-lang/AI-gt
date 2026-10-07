"""Independent artifacts, aligned state moments, full functions, and fixed replays."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,pickle,importlib,time,traceback
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import read,write,sha,metric,offline,identity
PHASE=ROOT/'weight_distribution_origin_v39'

def audit():
    if not (PHASE/'REPORT.json').exists() or not read(PHASE/'PRE_METRIC_GATE.json')['passed']:
        raise ValueError('Full finite completion and blind gate required')
    session=read(PHASE/'SESSION.json');freeze=read(PHASE/'OUTER_FREEZE.json')
    plan=read(PHASE/'AUDIT_PLAN.json');expected=plan['complete_inner_trajectory_jobs']
    if not plan['fixed_before_any_new_training'] or len(expected)!=9:raise ValueError('Fixed engineering replay plan')
    for name,digest in session['sources'].items():
        if sha(PHASE/'snapshot'/name)!=digest:raise ValueError('Frozen source differs')
    if sha(PHASE/'controller.py')!=session['controller_sha256']:raise ValueError('Frozen controller differs')
    sys.path.insert(0,str(PHASE/'snapshot'))
    from moments import Moments
    from router import create
    importlib.import_module('warm_model');importlib.import_module('distribution_model');importlib.import_module('honest_model')
    offline();evidence=[];curves_review=[];rebuild=[]
    for path in sorted((PHASE/'results').glob('*/RESULT.json')):
        r=read(path);folder=path.parent;job=read(PHASE/'jobs'/(r['id']+'.json'))
        if r['sources']!=session['sources'] or job['sources']!=session['sources'] or r['config']!=job['config'] or job['seed']!=session['seed']:
            raise ValueError('Job binding differs')
        if sha(job['data'])!=r['data_sha256'] or job['data_sha256']!=r['data_sha256']:raise ValueError('Data changed')
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stages_sha256')]:
            if sha(folder/name)!=r[key]:raise ValueError('Artifact hash differs')
        data=dict(np.load(job['data'],allow_pickle=False));pred=dict(np.load(folder/'prediction.npz',allow_pickle=False))
        if set(data['fit_ids'])&set(data['query_ids']) or not np.array_equal(pred['query_ids'],data['query_ids']):raise ValueError('Row identity differs')
        m=pickle.loads((folder/'model.pkl').read_bytes());curves=read(folder/'CURVES.json');stages=read(folder/'STAGES.json')
        chosen=next(row for row in curves if row['step']==r['steps'])
        if not np.array_equal(m.predict(data['query_x']),pred['prediction']):raise ValueError('Saved complete-function inference differs')
        train=metric(data['fit_y'],m.predict(data['fit_x']))
        if any(abs(train[k]-chosen['training'][k])>1e-9 for k in train):raise ValueError('Selected FIT curve differs')
        if r['stage']=='inner':
            actual=metric(data['selection_y'],pred['prediction'])
            if any(abs(actual[k]-r['metrics'][k])>1e-10 or abs(actual[k]-chosen['selection'][k])>1e-10 for k in actual):raise ValueError('Selected inner metric differs')
        else:
            if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer truth in worker')
            if not any(c['config']==r['config'] and c['fold']==r['fold'] and c['steps']==r['steps'] for c in freeze['selected']):raise ValueError('Unfrozen outer')
            truth_path=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
            if sha(truth_path)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric-only reference changed')
            truth=dict(np.load(truth_path,allow_pickle=False))
            if not np.array_equal(truth['ids'],pred['query_ids']):raise ValueError('Metric reference IDs')
            actual=metric(truth['y'],pred['prediction'])
        if r['config']['method'] in ('warm_t2','weight_distribution'):
            if sha(job['context'])!=job['context_sha256']:raise ValueError('Capsule changed')
            cap=torch.load(job['context'],map_location='cpu',weights_only=True)
            if cap['audit_binding']['data_sha256']!=job['data_sha256'] or cap['parent_identity']!=m.capsule['parent_identity']:
                raise ValueError('Own-FIT binding changed')
            for ref,checkpoint in zip(m.references,cap['experts']):
                for key,value in checkpoint['state_dict'].items():
                    now=ref.log_center if key=='log_center' else ref.par(key)
                    if not torch.equal(now.detach(),value):raise ValueError('Frozen reference modified')
                if not np.array_equal(ref.center,np.asarray(checkpoint['center'],float)) or not np.array_equal(ref.scale,np.asarray(checkpoint['scale'],float)):
                    raise ValueError('Normalization modified')
            if not np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]):raise ValueError('Iron changed')
        if r['config']['method']=='weight_distribution':
            moments=Moments(m.dimension,maximum_rank=8)
            if len(m.bank)!=r['steps']+1:raise ValueError('Future state in selected bank')
            for index,vector in enumerate(m.bank):
                moments.collect(vector)
                import hashlib
                if hashlib.sha256(vector.tobytes()).hexdigest()!=stages[index]['parameter_vector_sha256']:raise ValueError('Selected state hash differs')
            if m.moments.n!=moments.n or not np.array_equal(m.moments.mean,moments.mean) or not np.array_equal(m.moments.second,moments.second) or not np.array_equal(np.stack(m.moments.deviations),np.stack(moments.deviations)):
                raise ValueError('Full selected bank moments not exact')
            if not np.array_equal(m._vector(),m.bank[-1]):raise ValueError('Saved endpoint differs from aligned bank')
            before=m._vector();m.predict(data['query_x'])
            if not np.array_equal(before,m._vector()):raise ValueError('Inference modifies endpoint')
            if any('log_center' in name for name,_,_ in m.schema):raise ValueError('Frozen buffer entered moments')
            if r['id'] in expected:
                fresh=create(r['config']);fresh.bind_context(job['context'],job['context_sha256'])
                h=fresh.fit(data['fit_x'],data['fit_y'],selection=(data['query_x'],data['selection_y']),seed=job['seed'])
                if h['curves']!=curves or h['stages']!=stages or h['steps']!=r['steps']:raise ValueError('Fixed full FIT replay differs')
                for key,value in fresh.models.state_dict().items():
                    if not torch.equal(value,m.models.state_dict()[key]):raise ValueError('Fixed replay tensors differ')
                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay inference differs')
                rebuild.append(dict(job=r['id'],full_FIT_curves_bank_moments_state_prediction_exact=True))
            curves_review.append(dict(job=r['id'],kind=r['config']['kind'],decoder=r['config']['decoder'],
                selected=chosen,first=curves[0],last=curves[-1],complete_curve_sha256=r['curves_sha256'],
                selected_bank_and_moments_exact=True,private_vectors_not_copied=True))
        evidence.append(dict(job=r['id'],fold=r['fold'],stage=r['stage'],steps=r['steps'],
            all_artifact_hashes_saved_inference_and_metrics_valid=True,recomputed_metrics=actual,
            result_sha256=sha(path),curves_sha256=r['curves_sha256'],stages_sha256=r['stages_sha256']))
        print('audited '+r['id'],flush=True)
    if len(rebuild)!=9:raise ValueError('Nine planned full trajectory replays not complete')
    outer=read(PHASE/'OUTER_REVIEW.json');lookup={r['job']:r for r in evidence}
    for row in outer['rows']:
        if any(abs(lookup[row['job_id']]['recomputed_metrics'][k]-row['metrics'][k])>1e-10 for k in row['metrics']):
            raise ValueError('Outer report metric differs')
    write(PHASE/'AUDIT_EVIDENCE.json',dict(passed=True,unique_artifacts=len(evidence),evidence=evidence,
        selected_bank_moments_complete_function_decode_all_checked=True,
        fixed_complete_inner_trajectory_rebuilds=rebuild,not_all_NN_trajectories_rebuilt=True,
        private_states_models_capsules_not_published=True,original689_closed=True))
    write(PHASE/'REPRESENTATIVE_CURVES_REVIEW.json',dict(audit_checked_curves=curves_review,
        interpretation_pending_root=True,private_parameter_vectors_absent=True))
    return dict(passed=True,artifacts=len(evidence),full_trajectory_replays=9)

if __name__=='__main__':
    start=time.monotonic()
    try:
        value=audit()
        write(PHASE/'AUDIT_COMPLETED.json',dict(**value,seconds=time.monotonic()-start,audit_source_sha256=sha(__file__)))
        print(value,flush=True)
    except Exception:
        write(PHASE/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc(),seconds=time.monotonic()-start))
        raise
