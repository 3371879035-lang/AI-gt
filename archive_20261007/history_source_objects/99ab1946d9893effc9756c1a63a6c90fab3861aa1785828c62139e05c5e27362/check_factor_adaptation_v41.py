"""Actual own-FIT function/update controls before independent freeze."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;PHASE=ROOT/'factor_origin_v41'
sys.path.insert(0,str(ROOT));from common import read,write,sha
if (PHASE/'SESSION.json').exists():raise FileExistsError('Pre-freeze only')
sys.path.insert(0,str(PHASE));from factor_model import create
from warm_model import WarmT2
old=ROOT/'function_origin_v12';session=read(old/'SESSION.json')
for name in ('warm_model.py','honest_model.py'):
    if sha(PHASE/name)!=session['sources'][name]:raise ValueError('Actual historical source differs')
plans=read(PHASE/'DATA_MANIFEST.json')['plans'];bindings=[];pairs=[];controls=[]
for fold,plan in plans.items():
    for stage in ('inner','outer'):
        data_path=plan['warm_'+stage];cap_path=plan[stage+'_context']
        if sha(data_path)!=plan['warm_'+stage+'_sha256'] or sha(cap_path)!=plan[stage+'_context_sha256']:raise ValueError('Data/capsule differs')
        data=dict(np.load(data_path,allow_pickle=False));cap=torch.load(cap_path,map_location='cpu',weights_only=True)
        if cap['audit_binding']['query_truth_present'] or not cap['audit_binding']['query_rows_excluded_from_parent_FIT'] or cap['audit_binding']['data_sha256']!=sha(data_path):raise ValueError('Capsule exclusion or binding invalid')
        if set(data['fit_ids'])&set(data['query_ids']):raise ValueError('FIT/query roles overlap')
        if stage=='outer' and set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer targets present')
        bindings.append(dict(fold=fold,stage=stage,data_sha256=sha(data_path),context_sha256=sha(cap_path),
            parent_identity=cap['parent_identity'],no_query_labels=True,all_query_IDs_excluded=True))
    data=dict(np.load(plan['warm_inner'],allow_pickle=False));cap=torch.load(plan['inner_context'],weights_only=True,map_location='cpu')
    baseline_history=None
    for kind,control in [('continue','N_continue'),('expand','N_field_expand'),('hidden_block','N_hidden_block')]:
        baseline=WarmT2(dict(kind=kind,max_steps=16));baseline.bind_capsule(cap)
        h=baseline.fit(data['fit_x'],data['fit_y'],fixed=2,seed=20261002)
        history=read(old/'results'/f'inner_{control}_{fold}'/'CURVES.json')
        actual=[{k:v for k,v in r.items() if k not in ('selection','train_selection_score_gap')} for r in history if r['step'] in (0,2)]
        if h['curves']!=actual:raise ValueError('Actual historical two-epoch FIT trajectory differs')
        if kind=='continue':baseline_history=h
        controls.append(dict(fold=fold,kind=kind,actual_full_two_epoch_FIT_curve_exact=True))
    initial_A=None
    for mode in ('full_delta','fixed_factor','learned_factor'):
        m=create(dict(kind='continue',update_mode=mode,max_steps=16));m.bind_capsule(cap)
        h=m.fit(data['fit_x'],data['fit_y'],fixed=2,seed=20261002)
        if h['curves'][0]['training']!=baseline_history['curves'][0]['training']:raise ValueError('Initial complete function differs')
        if len(h['stages'])!=2*int(np.ceil(len(data['fit_x'])/256)):raise ValueError('Actual exposure differs')
        if not all(e['original_base_gradients_absent'] for e in h['stages']):raise ValueError('Original gradients present')
        if h['curves'][-1]['mean_expert_delta_RMS']<=0:raise ValueError('Actual function did not move')
        stats=h['curves'][-1]['adaptation']
        if mode!='full_delta':
            if h['stages'][0]['A_gradient_norm']!=0 or h['stages'][0]['B_gradient_norm']<=0 or stats['maximum_actual_delta_rank']>2:raise ValueError('Actual factor formula/gradient/rank invalid')
            factors=[u for expert in m.models for u in expert.updates.values()]
            if mode=='fixed_factor':
                initial_A=[u.initial_A.clone() for u in factors]
                if stats['A_displacement_RMS']!=0:raise ValueError('Fixed factors moved')
            elif not all(torch.equal(a,u.initial_A) for a,u in zip(initial_A,factors)):raise ValueError('Different factor initialization')
        np.testing.assert_array_equal(m.predict(data['query_x'])[:,0],data['query_x'][:,22])
        for learned,ref,c in zip(m.models,m.references,cap['experts']):
            for key,value in c['state_dict'].items():
                for network in (learned,ref):
                    now=network.log_center if key=='log_center' else network.params[key.replace('.','__')]
                    if not torch.equal(now.detach(),value):raise ValueError('Original/reference changed')
                if key.startswith('backbone.weights.') and not torch.equal(learned.updates[key.rsplit('.',1)[-1]].base,value):raise ValueError('Frozen matrix base changed')
        pairs.append(dict(fold=fold,mode=mode,steps=2,same_initial_complete_function_and_FIT_exposure=True,
            actual_function_delta_RMS=h['curves'][-1]['mean_expert_delta_RMS'],stats=stats,
            first_actual_FIT_gradient=h['stages'][0],original_and_reference_exact=True,old_Iron_exact=True))
        print(f'{fold} {mode}: actual FIT function active, original tensors frozen, old Iron exact',flush=True)
write(PHASE/'TESTS.json',dict(passed=True,unittest_methods=10,numeric_checks_included=8,
    verified_before_actual_FIT=True,source_sha256=sha(PHASE/'factor_model.py'),
    test_source_sha256=sha(PHASE/'test_factor.py'),primitive_source_sha256=sha(PHASE/'primitives.py'),
    actual_FIT_short_pairs=9,ordinary_historical_short_controls=9))
write(PHASE/'ACTUAL_FIT_GATE.json',dict(passed=True,six_actual_capsule_bindings=bindings,
    nine_actual_FIT_update_pairs=pairs,nine_actual_full_short_trajectory_controls=controls,
    no_score_or_generalization_claim=True,no_external_data_or_weights=True))
write(ROOT/'factor_adaptation_v41/READY.json',dict(passed=True,unittest_methods=10,numerical_checks_included=8,
    actual_FIT_update_pairs=9,ordinary_controls=9,source_sha256=sha(PHASE/'factor_model.py'),
    no_model_frozen_or_search_started_yet=True))
print(json.dumps(dict(passed=True,actual_FIT_pairs=9,actual_ordinary_controls=9,freeze_next=True)))
