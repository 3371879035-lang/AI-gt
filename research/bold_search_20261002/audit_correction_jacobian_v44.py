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
PHASE=ROOT/'correction_risk_origin_v44'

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
    from primitives import FieldMatrixUpdate
    importlib.import_module('warm_model');importlib.import_module('factor_model');importlib.import_module('edge_model');importlib.import_module('risk_model');importlib.import_module('honest_model')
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
        if r['config']['method'] in ('warm_t2','factor_adaptation','hidden_edge','correction_risk'):
            if sha(job['context'])!=job['context_sha256']:raise ValueError('Capsule changed')
            cap=torch.load(job['context'],map_location='cpu',weights_only=True)
            if cap['audit_binding']['data_sha256']!=job['data_sha256'] or cap['parent_identity']!=m.capsule['parent_identity']:raise ValueError('Own-FIT capsule binding changed')
            for ref,checkpoint in zip(m.references,cap['experts']):
                for key,value in checkpoint['state_dict'].items():
                    now=ref.log_center if key=='log_center' else ref.par(key)
                    if not torch.equal(now.detach(),value):raise ValueError('Frozen reference modified')
                if not np.array_equal(ref.center,np.asarray(checkpoint['center'],float)) or not np.array_equal(ref.scale,np.asarray(checkpoint['scale'],float)):raise ValueError('Frozen normalization modified')
            if not np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]):raise ValueError('Old Iron changed')
        if r['config']['method']=='factor_adaptation':
            selected_stats=m.statistics()
            if selected_stats!=chosen['adaptation']:raise ValueError('Selected hidden factor statistics differ')
            if not selected_stats['original_parameters_frozen']:raise ValueError('Original parameter is trainable')
            if m.mode!='full_delta' and selected_stats['maximum_actual_delta_rank']>2:raise ValueError('Rank bound violated')
            for learned,checkpoint in zip(m.models,cap['experts']):
                for key,value in checkpoint['state_dict'].items():
                    raw=learned.log_center if key=='log_center' else learned.params[key.replace('.','__')]
                    if not torch.equal(raw.detach(),value):raise ValueError('Original neural tensor changed')
                    if key.startswith('backbone.weights.'):
                        update=learned.updates[key.rsplit('.',1)[-1]]
                        if not torch.equal(update.base,value):raise ValueError('Frozen matrix base changed')
                        if m.mode=='fixed_factor' and (update.A.requires_grad or not torch.equal(update.A.detach(),update.initial_A)):raise ValueError('Fixed A moved')
            trained_steps=r['config']['max_steps'] if r['stage']=='inner' else r['steps']
            if len(stages)!=int(trained_steps)*int(np.ceil(len(data['fit_x'])/256)) or any(not event['original_base_gradients_absent'] for event in stages):raise ValueError('Hidden-update exposure/gradient protocol invalid')
            before={key:value.clone() for key,value in m.models.state_dict().items()}
            m.predict(data['query_x'])
            if any(not torch.equal(value,m.models.state_dict()[key]) for key,value in before.items()):raise ValueError('Query inference modified private state')
            if r['id'] in expected:
                fresh=create(r['config']);fresh.bind_context(job['context'],job['context_sha256'])
                h=fresh.fit(data['fit_x'],data['fit_y'],selection=(data['query_x'],data['selection_y']),seed=job['seed'])
                if h['curves']!=curves or h['stages']!=stages or h['steps']!=r['steps']:raise ValueError('Fixed complete FIT replay differs')
                for key,value in fresh.models.state_dict().items():
                    if not torch.equal(value,m.models.state_dict()[key]):raise ValueError('Fixed replay final tensors differ')
                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay inference differs')
                rebuild.append(dict(job=r['id'],full_FIT_curves_events_all_original_and_factor_tensors_prediction_exact=True))
            if r['stage']=='inner':
                curves_review.append(dict(job=r['id'],mode=r['config']['update_mode'],selected=chosen,first=curves[0],last=curves[-1],
                    complete_curve_sha256=r['curves_sha256'],selected_factor_and_frozen_original_states_exact=True,
                    private_states_not_copied=True))
        if r['config']['method']=='hidden_edge':
            from edge_model import SplineExpert
            selected_stats=m.statistics()
            if selected_stats!=chosen['adaptation'] or not selected_stats['original_parameters_frozen']:
                raise ValueError('Selected nonlinear edge statistics/base differs')
            if selected_stats['FIT_float64_constant_linear_projection_residual']>1e-8 or selected_stats['FIT_float32_forward_projection_residual']>1e-5:
                raise ValueError('Selected finite projection invalid')
            for learned,checkpoint in zip(m.models,cap['experts']):
                for key,value in checkpoint['state_dict'].items():
                    now=learned.log_center if key=='log_center' else learned.params[key.replace('.','__')]
                    if not torch.equal(now.detach(),value):raise ValueError('Frozen original nonlinear-edge base changed')
                fresh_map=SplineExpert(checkpoint,r['config']['edge_mode'],data['fit_x'][:,:22])
                for key in ('lo','span','constant','projection'):
                    if not torch.equal(getattr(fresh_map.coords,key),getattr(learned.coords,key)):
                        raise ValueError('Actual FIT-only hidden map reconstruction differs')
            trained_steps=r['config']['max_steps'] if r['stage']=='inner' else r['steps']
            if len(stages)!=int(trained_steps)*int(np.ceil(len(data['fit_x'])/256)) or any(not event['original_base_gradients_absent'] for event in stages):
                raise ValueError('Nonlinear edge FIT exposure/frozen-gradient protocol invalid')
            tensors={key:value.clone() for key,value in m.models.state_dict().items()}
            map_states=[{key:getattr(net.coords,key).clone() for key in ('lo','span','constant','projection')} for net in m.models]
            m.predict(data['query_x'])
            if any(not torch.equal(value,m.models.state_dict()[key]) for key,value in tensors.items()):raise ValueError('Query modifies nonlinear edge tensors')
            for net,stored in zip(m.models,map_states):
                if any(not torch.equal(value,getattr(net.coords,key)) for key,value in stored.items()):raise ValueError('Query modifies fixed FIT map')
            if r['id'] in expected:
                fresh=create(r['config']);fresh.bind_context(job['context'],job['context_sha256'])
                h=fresh.fit(data['fit_x'],data['fit_y'],selection=(data['query_x'],data['selection_y']),seed=job['seed'])
                if h['curves']!=curves or h['stages']!=stages or h['steps']!=r['steps']:raise ValueError('Fixed complete nonlinear FIT replay differs')
                for key,value in fresh.models.state_dict().items():
                    if not torch.equal(value,m.models.state_dict()[key]):raise ValueError('Replay nonlinear edge final tensors differ')
                for a,b in zip(fresh.models,m.models):
                    for key in ('lo','span','constant','projection'):
                        if not torch.equal(getattr(a.coords,key),getattr(b.coords,key)):raise ValueError('Replay fixed FIT coordinate state differs')
                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay nonlinear inference differs')
                rebuild.append(dict(job=r['id'],full_FIT_curves_events_original_edge_tensors_maps_prediction_exact=True))
            if r['stage']=='inner':
                curves_review.append(dict(job=r['id'],mode=r['config']['edge_mode'],selected=chosen,first=curves[0],last=curves[-1],
                    complete_curve_sha256=r['curves_sha256'],selected_coefficients_and_frozen_maps_exact=True,
                    private_states_not_copied=True))
        if r['config']['method']=='correction_risk':
            selected_stats=m.statistics()
            if selected_stats!=chosen['adaptation'] or not selected_stats['original_parameters_frozen']:raise ValueError('Selected risk parameter state differs')
            if m.jacobian_summary(data['fit_x'][:,:22])!=chosen['FIT_correction_Jacobian']:raise ValueError('Selected FIT derivative risk differs')
            center=torch.tensor(data['fit_x'][:,:21].mean(0),dtype=torch.float64)
            scale=torch.tensor(np.maximum(data['fit_x'][:,:21].std(0),1e-12),dtype=torch.float64)
            if not torch.equal(center,m.FIT_center) or not torch.equal(scale,m.FIT_scale) or m.unit!=float(data['fit_y'][:,1].mean()):raise ValueError('FIT-only risk coordinate/unit differs')
            for learned,checkpoint in zip(m.models,cap['experts']):
                for key,value in checkpoint['state_dict'].items():
                    raw=learned.log_center if key=='log_center' else learned.params[key.replace('.','__')]
                    if not torch.equal(raw.detach(),value):raise ValueError('Frozen original risk tensor differs')
                if m.parameter_class=='affine':
                    for layer in range(learned.depth-1):
                        if not torch.equal(learned.updates[str(layer)].base,checkpoint['state_dict'][f'backbone.weights.{layer}']):raise ValueError('Frozen affine base differs')
                else:
                    from edge_model import SplineExpert
                    actual_map=SplineExpert(checkpoint,m.parameter_class,data['fit_x'][:,:22])
                    for key in ('lo','span','constant','projection'):
                        if not torch.equal(getattr(actual_map.coords,key),getattr(learned.coords,key)):raise ValueError('FIT-only spline map differs')
            trained_steps=r['config']['max_steps'] if r['stage']=='inner' else r['steps']
            if len(stages)!=int(trained_steps)*int(np.ceil(len(data['fit_x'])/256)) or any(not e['original_base_gradients_absent'] or not e['reference_input_derivative_preserved'] or not e['category_derivative_excluded'] for e in stages):raise ValueError('FIT risk exposure/gradient protocol differs')
            before={k:v.clone() for k,v in m.models.state_dict().items()}
            m.predict(data['query_x'])
            if any(not torch.equal(v,m.models.state_dict()[k]) for k,v in before.items()):raise ValueError('Query changed risk parameters')
            if r['id'] in expected:
                fresh=create(r['config']);fresh.bind_context(job['context'],job['context_sha256'])
                h=fresh.fit(data['fit_x'],data['fit_y'],selection=(data['query_x'],data['selection_y']),seed=job['seed'])
                if h['curves']!=curves or h['stages']!=stages or h['steps']!=r['steps']:raise ValueError('Complete FIT risk replay differs')
                for key,value in fresh.models.state_dict().items():
                    if not torch.equal(value,m.models.state_dict()[key]):raise ValueError('Replay selected risk tensors differ')
                if not torch.equal(fresh.FIT_center,m.FIT_center) or not torch.equal(fresh.FIT_scale,m.FIT_scale):raise ValueError('Replay FIT coordinates differ')
                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay risk inference differs')
                rebuild.append(dict(job=r['id'],complete_FIT_curve_events_parameter_and_coordinate_state_prediction_exact=True))
            if r['stage']=='inner':
                curves_review.append(dict(job=r['id'],parameter_class=m.parameter_class,selected=chosen,first=curves[0],last=curves[-1],
                    complete_curve_sha256=r['curves_sha256'],selected_FIT_derivative_risk_recomputed=True,private_states_not_copied=True))
        evidence.append(dict(job=r['id'],fold=r['fold'],stage=r['stage'],steps=r['steps'],
            all_artifact_hashes_saved_inference_and_metrics_valid=True,recomputed_metrics=actual,
            result_sha256=sha(path),curves_sha256=r['curves_sha256'],stages_sha256=r['stages_sha256']))
        print('audited '+r['id'],flush=True)
    if len(rebuild)!=9:raise ValueError('Nine planned full trajectory checks incomplete')
    outer=read(PHASE/'OUTER_REVIEW.json');lookup={r['job']:r for r in evidence}
    for row in outer['rows']:
        if any(abs(lookup[row['job_id']]['recomputed_metrics'][k]-row['metrics'][k])>1e-10 for k in row['metrics']):raise ValueError('Outer report metric differs')
    write(PHASE/'AUDIT_EVIDENCE.json',dict(passed=True,unique_artifacts=len(evidence),evidence=evidence,
        all_selected_correction_risk_coordinates_maps_and_frozen_originals_checked=True,fixed_complete_inner_trajectory_rebuilds=rebuild,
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
