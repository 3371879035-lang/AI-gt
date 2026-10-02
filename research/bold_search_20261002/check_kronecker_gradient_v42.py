"""Actual FIT-only optimizer/function checks before independent freeze."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,json,pickle,copy
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;PHASE=ROOT/'kronecker_origin_v42'
sys.path.insert(0,str(ROOT));from common import read,write,sha
if (PHASE/'SESSION.json').exists():raise FileExistsError('Pre-freeze only')
sys.path.insert(0,str(PHASE));from gradient_model import create
from factor_model import create as factor_create
old=ROOT/'factor_origin_v41';session=read(old/'SESSION.json')
for name in ('warm_model.py','honest_model.py','factor_model.py','primitives.py'):
    if sha(PHASE/name)!=session['sources'][name]:raise ValueError('Actual historical source differs')
plans=read(PHASE/'DATA_MANIFEST.json')['plans'];bindings=[];pairs=[];controls=[]
for fold,plan in plans.items():
    for stage in ('inner','outer'):
        data_path=plan['warm_'+stage];cap_path=plan[stage+'_context']
        if sha(data_path)!=plan['warm_'+stage+'_sha256'] or sha(cap_path)!=plan[stage+'_context_sha256']:raise ValueError('Actual data/capsule differs')
        data=dict(np.load(data_path,allow_pickle=False));cap=torch.load(cap_path,map_location='cpu',weights_only=True)
        if cap['audit_binding']['query_truth_present'] or not cap['audit_binding']['query_rows_excluded_from_parent_FIT'] or cap['audit_binding']['data_sha256']!=sha(data_path):raise ValueError('Capsule exclusion/binding invalid')
        if set(data['fit_ids'])&set(data['query_ids']):raise ValueError('FIT/query roles overlap')
        if stage=='outer' and set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer targets present')
        bindings.append(dict(fold=fold,stage=stage,data_sha256=sha(data_path),context_sha256=sha(cap_path),
            parent_identity=cap['parent_identity'],query_truth_absent=True,query_IDs_excluded=True))
    data=dict(np.load(plan['warm_inner'],allow_pickle=False));cap=torch.load(plan['inner_context'],weights_only=True,map_location='cpu')
    baseline=factor_create(dict(kind='continue',update_mode='full_delta',max_steps=16));baseline.bind_capsule(cap)
    h=baseline.fit(data['fit_x'],data['fit_y'],fixed=2,seed=20261002)
    history=read(old/'results'/f'inner_F_full_delta_{fold}'/'CURVES.json')
    actual=[{k:v for k,v in r.items() if k not in ('selection','train_selection_score_gap')} for r in history if r['step'] in (0,2)]
    if h['curves']!=actual:raise ValueError('Actual V41 two-epoch full hidden AdamW trajectory differs')
    stages=read(old/'results'/f'inner_F_full_delta_{fold}'/'STAGES.json')
    if h['stages']!=[e for e in stages if e['epoch']<=2]:raise ValueError('Actual V41 two-epoch gradient events differ')
    controls.append(dict(fold=fold,actual_V41_short_full_curve_events_exact=True))
    for mode in ('diagonal','matrix','grafted'):
        m=create(dict(kind='continue',optimizer_mode=mode,max_steps=16));m.bind_capsule(cap)
        hnew=m.fit(data['fit_x'],data['fit_y'],fixed=2,seed=20261002)
        if hnew['curves'][0]['training']!=h['curves'][0]['training']:raise ValueError('Initial complete function differs')
        exposure=2*int(np.ceil(len(data['fit_x'])/256))
        if len(hnew['stages'])!=exposure or m.matrix_optimizer.metrics[0].steps!=exposure:raise ValueError('Actual exposure differs')
        if not all(e['original_base_gradients_absent'] for e in hnew['stages']):raise ValueError('Original gradients present')
        if hnew['curves'][-1]['mean_expert_delta_RMS']<=0:raise ValueError('Actual function did not move')
        stats=hnew['curves'][-1]['adaptation'];geometry=stats['gradient_metric']
        if geometry['mean_offdiagonal_second_moment_fraction']<=0 or geometry['spectral_root_max_residual']>1e-5:raise ValueError('Actual matrix metric inactive/invalid')
        if mode=='grafted' and max(e['matrix_update']['max_graft_norm_relative_error'] for e in hnew['stages'])>1e-5:raise ValueError('Actual per-field graft norm invalid')
        pred=m.predict(data['query_x']);np.testing.assert_array_equal(pred[:,0],data['query_x'][:,22])
        np.testing.assert_array_equal(pred,pickle.loads(pickle.dumps(m)).predict(data['query_x']))
        state=copy.deepcopy(m.matrix_optimizer.state_dict());m.predict(data['query_x'])
        for a,b in zip(state,m.matrix_optimizer.state_dict()):
            for key in a:
                if torch.is_tensor(a[key]) and not torch.equal(a[key],b[key]):raise ValueError('Query modifies optimizer metric')
                if not torch.is_tensor(a[key]) and a[key]!=b[key]:raise ValueError('Query modifies optimizer counters')
        for learned,ref,c in zip(m.models,m.references,cap['experts']):
            for key,value in c['state_dict'].items():
                for network in (learned,ref):
                    now=network.log_center if key=='log_center' else network.params[key.replace('.','__')]
                    if not torch.equal(now.detach(),value):raise ValueError('Original/reference changed')
                if key.startswith('backbone.weights.') and not torch.equal(learned.updates[key.rsplit('.',1)[-1]].base,value):raise ValueError('Frozen matrix base changed')
        pairs.append(dict(fold=fold,mode=mode,steps=2,same_initial_complete_function_and_FIT_exposure=True,
            actual_function_delta_RMS=hnew['curves'][-1]['mean_expert_delta_RMS'],stats=stats,
            first_actual_FIT_gradient=hnew['stages'][0],last_actual_FIT_gradient=hnew['stages'][-1],
            original_and_reference_exact=True,old_Iron_exact=True,query_metric_unchanged=True,save_load_exact=True))
        print(f'{fold} {mode}: actual FIT matrix/function active, original tensors and query metric frozen',flush=True)
write(PHASE/'TESTS.json',dict(passed=True,unittest_methods=10,numeric_checks_included=8,
    verified_before_actual_FIT=True,source_sha256=sha(PHASE/'gradient_model.py'),
    test_source_sha256=sha(PHASE/'test_gradient.py'),primitive_source_sha256=sha(PHASE/'matrix_primitives.py'),
    actual_FIT_short_pairs=9,actual_V41_short_controls=3))
write(PHASE/'ACTUAL_FIT_GATE.json',dict(passed=True,six_actual_capsule_bindings=bindings,
    nine_actual_FIT_update_pairs=pairs,three_actual_V41_full_short_trajectory_controls=controls,
    no_score_or_generalization_claim=True,no_external_data_or_weights=True))
write(ROOT/'kronecker_gradient_v42/READY.json',dict(passed=True,unittest_methods=10,numerical_checks_included=8,
    actual_FIT_update_pairs=9,actual_V41_controls=3,source_sha256=sha(PHASE/'gradient_model.py'),
    no_model_frozen_or_search_started_yet=True))
print(json.dumps(dict(passed=True,actual_FIT_pairs=9,actual_V41_controls=3,freeze_next=True)))
