"""Engineering tests and actual own-FIT pairings, before any search freeze."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,subprocess,copy,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;PHASE=ROOT/'weight_distribution_origin_v39'
sys.path.insert(0,str(ROOT))
from common import read,write,sha
if (PHASE/'SESSION.json').exists():raise FileExistsError('Checks must precede immutable search freeze')
result=subprocess.run([r'D:\python\python.exe','-X','utf8','-B','test_distribution.py','-v'],cwd=PHASE,capture_output=True,text=True,encoding='utf8')
print(result.stdout+result.stderr,flush=True)
write(PHASE/'TESTS.json',dict(passed=result.returncode==0,test_count=11,numerical_primitives=8,
    log=result.stdout+result.stderr,official_FIT_not_in_tiny_tests=True))
if result.returncode:raise RuntimeError('Necessary engineering checks failed')
sys.path.insert(0,str(PHASE))
from distribution_model import create
from warm_model import WarmT2
old=ROOT/'function_origin_v12';session=read(old/'SESSION.json');gate=read(PHASE/'CAPSULE_GATE.json')
if not gate['passed']:raise ValueError('Original actual capsule gate failed')
for name in ('warm_model.py','honest_model.py'):
    if sha(PHASE/name)!=session['sources'][name]:raise ValueError('Actual V12 source control changed')
plans=read(PHASE/'DATA_MANIFEST.json')['plans'];evidence=[]
for fold,plan in plans.items():
    for stage in ('inner','outer'):
        path=plan['warm_'+stage];context=plan[stage+'_context']
        if sha(path)!=plan['warm_'+stage+'_sha256'] or sha(context)!=plan[stage+'_context_sha256']:raise ValueError('Historical data/capsule changed')
        d=dict(np.load(path,allow_pickle=False));cap=torch.load(context,weights_only=True,map_location='cpu')
        if cap['audit_binding']['query_truth_present'] or not cap['audit_binding']['query_rows_excluded_from_parent_FIT']:
            raise ValueError('Illegal query context')
        if cap['audit_binding']['data_sha256']!=sha(path) or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Capsule row binding')
        if stage=='outer' and set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer truth present')
        for kind in ('continue','expand','hidden_block'):
            m=create(dict(kind=kind,decoder='gaussian_integral',max_steps=16));m.bind_capsule(cap)
            m.fit(d['fit_x'],d['fit_y'],fixed=0,seed=20261002)
            np.testing.assert_array_equal(m.predict(d['query_x']),d['query_x'][:,22:24])
        evidence.append(dict(fold=fold,stage=stage,fit_rows=len(d['fit_x']),query_rows=len(d['query_x']),
            parent_identity=cap['parent_identity'],data_sha256=sha(path),context_sha256=sha(context),
            all_topology_initial_full_functions_exact=True,query_target_physically_absent=stage=='outer',
            FIT_parent_in_sample_not_OOF=True))
    # Real label-blind refit exposure, not an inner-score claim.
    d=dict(np.load(plan['warm_inner'],allow_pickle=False));cap=torch.load(plan['inner_context'],weights_only=True,map_location='cpu')
    for kind in ('continue','expand','hidden_block'):
        ordinary=WarmT2(dict(kind=kind,max_steps=16));ordinary.bind_capsule(cap)
        history=ordinary.fit(d['fit_x'],d['fit_y'],fixed=2,seed=20261002)
        first=None
        for decoder in ('parameter_mean','function_mean','gaussian_integral'):
            model=create(dict(kind=kind,decoder=decoder,max_steps=16));model.bind_capsule(cap)
            h=model.fit(d['fit_x'],d['fit_y'],fixed=2,seed=20261002)
            if history['curves']!=[c['ordinary_endpoint'] for c in h['curves']]:raise ValueError('Actual ordinary exposure changed')
            for name,value in ordinary.models.state_dict().items():
                if not torch.equal(value,model.models.state_dict()[name]):raise ValueError('Actual endpoint tensor changed')
            if first is None:first=h['stages']
            elif first!=h['stages']:raise ValueError('Actual decoder banks differ')
            if any('log_center' in name for name,_,_ in model.schema):raise ValueError('Reference buffer entered bank')
            np.testing.assert_array_equal(model.predict(d['query_x'])[:,0],d['query_x'][:,22])
        print(f'{fold} {kind} three decoders, ordinary full two-epoch exposure and all tensors exact',flush=True)
write(PHASE/'ACTUAL_FIT_GATE.json',dict(passed=True,six_actual_capsule_contexts=evidence,
    short_full_FIT_pairings=27,ordinary_short_controls=9,all_short_trajectory_and_endpoint_tensors_exact=True,
    actual_schema_only_trainable_parameters=True,first_source_hash=sha(PHASE/'distribution_model.py'),
    actual_V12_source_exact=True,score_or_generalization_claim=False))
write(ROOT/'weight_distribution_v39/READY.json',dict(passed=True,engineering_tests=11,numerical_checks=8,
    actual_short_pairs=27,ordinary_controls=9,source_sha256=sha(PHASE/'distribution_model.py'),
    search_not_started=True))
print(json.dumps(dict(passed=True,actual_short_pairs=27,ordinary_controls=9,freeze_next=True)))
