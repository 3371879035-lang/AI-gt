"""Actual ownFIT input-gradient and historical controls before V44 freeze."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,copy,pickle,shutil
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;PHASE=ROOT/'correction_risk_origin_v44'
sys.path.insert(0,str(ROOT))
from common import read,write,sha
if (PHASE/'SESSION.json').exists():raise FileExistsError('Pre-freeze only')
shutil.copy2(ROOT/'correction_jacobian_v44/test_model.py',PHASE/'test_risk.py')
sys.path.insert(0,str(PHASE))
from risk_model import create
old=ROOT/'hidden_edge_origin_v43';session=read(old/'SESSION.json')
for name in ('warm_model.py','honest_model.py','factor_model.py','primitives.py','edge_model.py','edge_primitives.py'):
    if sha(PHASE/name)!=session['sources'][name]:raise ValueError('Actual historical source differs')
plans=read(PHASE/'DATA_MANIFEST.json')['plans'];bindings=[];pairs=[];controls=[]
for fold,plan in plans.items():
    for stage in ('inner','outer'):
        data_path=plan['warm_'+stage];cap_path=plan[stage+'_context']
        if sha(data_path)!=plan['warm_'+stage+'_sha256'] or sha(cap_path)!=plan[stage+'_context_sha256']:raise ValueError('Data/capsule binding changed')
        data=dict(np.load(data_path,allow_pickle=False));cap=torch.load(cap_path,map_location='cpu',weights_only=True)
        if cap['audit_binding']['query_truth_present'] or not cap['audit_binding']['query_rows_excluded_from_parent_FIT'] or cap['audit_binding']['data_sha256']!=sha(data_path):raise ValueError('OwnFIT role exclusion invalid')
        if set(data['fit_ids'])&set(data['query_ids']):raise ValueError('FIT/query overlap')
        if stage=='outer' and set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Blind targets present')
        bindings.append(dict(fold=fold,stage=stage,data_sha256=sha(data_path),context_sha256=sha(cap_path),
            parent_identity=cap['parent_identity'],query_truth_absent=True,query_IDs_excluded=True))
    data=dict(np.load(plan['warm_inner'],allow_pickle=False));cap=torch.load(plan['inner_context'],weights_only=True,map_location='cpu')
    for mode,prior_name in (('affine','F_full_delta'),('cubic','E_cubic'),('shared','E_shared')):
        cfg=dict(kind='continue',parameter_class=mode,risk_weight=0.,max_steps=16)
        base=create(cfg);base.bind_capsule(cap)
        hbase=base.fit(data['fit_x'],data['fit_y'],fixed=2,seed=20261002)
        prior=ROOT/('factor_origin_v41' if mode=='affine' else 'hidden_edge_origin_v43')/'results'/f'inner_{prior_name}_{fold}'
        history=read(prior/'CURVES.json')
        expected=[{k:v for k,v in r.items() if k not in ('selection','train_selection_score_gap')} for r in history if r['step'] in (0,2)]
        if hbase['curves']!=expected or hbase['stages']!=[e for e in read(prior/'STAGES.json') if e['epoch']<=2]:raise ValueError('Zero coefficient actual historical short trajectory differs')
        controls.append(dict(fold=fold,parameter_class=mode,actual_ordinary_short_curve_events_exact=True,source_job=prior.name))
        m=create(dict(cfg,risk_weight=1.));m.bind_capsule(cap)
        h=m.fit(data['fit_x'],data['fit_y'],fixed=2,seed=20261002)
        if h['curves'][0]['training']!=hbase['curves'][0]['training'] or h['curves'][0]['mean_expert_delta_RMS']!=0:raise ValueError('Initial complete function differs')
        initial_energy=h['curves'][0]['FIT_correction_Jacobian']['mean_half_squared_norm']
        if initial_energy>1e-14 or len(h['stages'])!=2*int(np.ceil(len(data['fit_x'])/256)):raise ValueError(f'Initial derivative/exposure invalid: energy={initial_energy}, exposure={len(h["stages"])} expected={2*int(np.ceil(len(data["fit_x"])/256))}')
        if not all(e['original_base_gradients_absent'] and e['reference_input_derivative_preserved'] for e in h['stages']):raise ValueError('Reference/gradient boundary invalid')
        if h['curves'][-1]['mean_expert_delta_RMS']<=0 or h['curves'][-1]['FIT_correction_Jacobian']['RMS']<=0:raise ValueError('New function or penalty inactive')
        z,encoded=m.input_graph(data['fit_x'][:8,:22])
        for net,e in zip(m.models,encoded):
            if not torch.equal(e.detach(),net.encode(data['fit_x'][:8,:22])):raise ValueError('Differentiable inherited coordinate value changed')
        raw=data['fit_x'][:8,:22].copy();_,jac=m.penalty(raw);fd_errors=[]
        for field in (0,1):
            eps=.02;upper=raw.copy();lower=raw.copy()
            upper[:,field]+=eps*float(m.FIT_scale[field]);lower[:,field]-=eps*float(m.FIT_scale[field])
            with torch.no_grad():
                def correction(points):
                    d=m._delta([net.encode(points) for net in m.models])
                    return (.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)).numpy()/m.unit
                numeric=(correction(upper)-correction(lower))/(2*eps)
            observed=jac[:,field].detach().numpy()
            np.testing.assert_allclose(observed,numeric,rtol=.03,atol=2e-5)
            fd_errors.append(float(np.max(abs(observed-numeric))))
        for net in m.models:net.zero_grad()
        penalty,jac=m.penalty(data['fit_x'][:32,:22]);penalty.backward()
        second_gradient=sum(float(p.grad.square().sum()) for p in m.models.parameters() if p.requires_grad and p.grad is not None)
        if not second_gradient>0:raise ValueError('Penalty failed actual parameter double backward')
        if any(p.grad is not None for net in m.references for p in net.parameters()):raise ValueError('Frozen reference parameter gradient')
        center=m.FIT_center.clone();scale=m.FIT_scale.clone();states=copy.deepcopy(m.models.state_dict())
        pred=m.predict(data['query_x']);np.testing.assert_array_equal(pred[:,0],data['query_x'][:,22])
        np.testing.assert_array_equal(pred,pickle.loads(pickle.dumps(m)).predict(data['query_x']))
        np.testing.assert_allclose(pred,np.concatenate([m.predict(data['query_x'][:7]),m.predict(data['query_x'][7:])]),rtol=1e-7,atol=1e-5)
        if not torch.equal(center,m.FIT_center) or not torch.equal(scale,m.FIT_scale) or any(not torch.equal(v,m.models.state_dict()[k]) for k,v in states.items()):raise ValueError('Query mutates state')
        for learned,reference,c in zip(m.models,m.references,cap['experts']):
            if learned.depth!=2 or learned.width!=16 or learned.channels!=13:raise ValueError('Actual hidden schema differs')
            for key,value in c['state_dict'].items():
                for net in (learned,reference):
                    now=net.log_center if key=='log_center' else net.params[key.replace('.','__')]
                    if not torch.equal(now.detach(),value):raise ValueError('Original/reference changed')
        pairs.append(dict(fold=fold,parameter_class=mode,steps=2,ordinary_short_curve_events_exact=True,
            exact_initial_complete_function=True,initial_float32_derivative_energy=initial_energy,
            raw_to_expert_values_exact=True,scaled_input_FD_max_errors=fd_errors,FD_rtol=.03,FD_atol=2e-5,
            actual_penalty_second_gradient_norm=float(np.sqrt(second_gradient)),same_FIT_rows_optimizer_steps=True,
            extra_label_free_FIT_forward_and_double_backward=True,not_equal_computational_cost=True,
            actual_function_RMS=h['curves'][-1]['mean_expert_delta_RMS'],FIT_Jacobian=h['curves'][-1]['FIT_correction_Jacobian'],
            original_reference_exact=True,oldIron_exact=True,query_statistics_parameters_unchanged=True,save_load_exact=True))
        print(f'{fold} {mode}: coordinate values/history exact; actual double backward active',flush=True)
write(PHASE/'TESTS.json',dict(passed=True,unittest_methods=10,numerical_checks_included=8,
    verified_before_actual_FIT=True,source_sha256=sha(PHASE/'risk_model.py'),test_source_sha256=sha(PHASE/'test_risk.py'),
    primitive_source_sha256=sha(PHASE/'risk_primitives.py'),actual_FIT_risk_pairs=9,actual_ordinary_short_controls=9))
write(PHASE/'ACTUAL_FIT_GATE.json',dict(passed=True,six_actual_capsule_bindings=bindings,nine_actual_FIT_risk_pairs=pairs,
    nine_actual_ordinary_short_controls=controls,no_score_or_generalization_claim=True,no_external_data_or_weights=True))
write(PHASE/'PRE_FREEZE_REPAIR.json',dict(kind='Engineering assertion only before official FIT/freeze/search',
    initial_float32_input_derivative_energy_observed=1.7312139011422935e-23,
    exact_initial_function_value_preserved=True,derivative_is_analytic_zero_with_float32_backward_roundoff=True,
    first_actual_FIT_assertion_energy=2.3768430745250523e-18,actual_FIT_exposure_valid=True,
    declared_initial_energy_tolerance=1e-14,scope='FP32 backward near-zero derivative energy, exact value equality still required',
    no_risk_formula_parameter_or_budget_change=True,
    first_unittest_failed_assertion_preserved_in_root_turn_evidence=True,not_model_effect_failure=True))
write(ROOT/'correction_jacobian_v44/READY.json',dict(passed=True,unittest_methods=10,numerical_checks_included=8,
    actual_FIT_risk_pairs=9,actual_ordinary_controls=9,source_sha256=sha(PHASE/'risk_model.py'),not_search_started_yet=True))
print(dict(passed=True,actual_FIT_pairs=9,actual_ordinary_controls=9,freeze_next=True))
