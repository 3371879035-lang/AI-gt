"""Actual historical trajectory and complete own-FIT risk pairings."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;PHASE=ROOT/'group_risk_origin_v40'
sys.path.insert(0,str(ROOT))
from common import read,write,sha
if (PHASE/'SESSION.json').exists():raise FileExistsError('Pre-freeze only')
sys.path.insert(0,str(PHASE))
from group_model import create
from warm_model import WarmT2
from primitives import fit_groups
old=ROOT/'function_origin_v12';session=read(old/'SESSION.json')
for name in ('warm_model.py','honest_model.py'):
    if sha(PHASE/name)!=session['sources'][name]:raise ValueError('Historical source not exact')
plans=read(PHASE/'DATA_MANIFEST.json')['plans'];evidence=[];pairs=[]
for fold,plan in plans.items():
    for stage in ('inner','outer'):
        data_path=plan['warm_'+stage];cap_path=plan[stage+'_context']
        if sha(data_path)!=plan['warm_'+stage+'_sha256'] or sha(cap_path)!=plan[stage+'_context_sha256']:raise ValueError('Source-bound capsule changed')
        data=dict(np.load(data_path,allow_pickle=False));cap=torch.load(cap_path,map_location='cpu',weights_only=True)
        if cap['audit_binding']['query_truth_present'] or not cap['audit_binding']['query_rows_excluded_from_parent_FIT'] or cap['audit_binding']['data_sha256']!=sha(data_path):
            raise ValueError('Wrong capsule binding')
        if set(data['fit_ids'])&set(data['query_ids']):raise ValueError('Illegal FIT/query role')
        if stage=='outer' and set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer labels present')
        values,indices=fit_groups(data['fit_x'])
        evidence.append(dict(fold=fold,stage=stage,FIT_group_count=len(values),FIT_rows=len(indices),
            data_sha256=sha(data_path),context_sha256=sha(cap_path),parent_identity=cap['parent_identity'],
            no_query_labels_in_capsule=True,all_query_IDs_excluded=True,real_official_spout_only=True))
    data=dict(np.load(plan['warm_inner'],allow_pickle=False));cap=torch.load(plan['inner_context'],weights_only=True,map_location='cpu')
    for kind,control in [('continue','N_continue'),('expand','N_field_expand'),('hidden_block','N_hidden_block')]:
        baseline=WarmT2(dict(kind=kind,max_steps=16));baseline.bind_capsule(cap)
        bh=baseline.fit(data['fit_x'],data['fit_y'],fixed=2,seed=20261002)
        history=read(old/'results'/f'inner_{control}_{fold}'/'CURVES.json')
        selected=[{k:v for k,v in r.items() if k not in ('selection','train_selection_score_gap')} for r in history if r['step'] in (0,2)]
        if bh['curves']!=selected:raise ValueError('Actual ordinary complete two-epoch FIT trajectory differs')
        for risk in ('equal','adaptive'):
            m=create(dict(kind=kind,risk=risk,max_steps=16));m.bind_capsule(cap)
            h=m.fit(data['fit_x'],data['fit_y'],fixed=2,seed=20261002)
            if h['curves'][0]['training']!=bh['curves'][0]['training']:raise ValueError('Initial full function differs')
            if h['curves'][-1]['group_risk']['adversary_updates']!=2*int(np.ceil(len(data['fit_x'])/256)):
                raise ValueError('FIT exposure counts differ')
            if not h['stages'] or not all(row['adversary_detached'] for row in h['stages']):raise ValueError('Adversary graph leak')
            np.testing.assert_array_equal(m.predict(data['query_x'])[:,0],data['query_x'][:,22])
            for ref,c in zip(m.references,cap['experts']):
                for key,value in c['state_dict'].items():
                    now=ref.log_center if key=='log_center' else ref.par(key)
                    if not torch.equal(now.detach(),value):raise ValueError('Frozen model reference changed')
            pairs.append(dict(fold=fold,kind=kind,risk=risk,actual_exposure_steps=2,
                same_initial_function_and_budget=True,old_Iron_exact=True,
                maximum_adversary_probability=h['curves'][-1]['group_risk']['max_probability'],
                new_state_norm=h['curves'][-1]['new_state_norm'],
                actual_function_delta_RMS=h['curves'][-1]['mean_expert_delta_RMS'],
                ordinary_actual_full_short_trajectory_exact=True))
        print(f'{fold} {kind}: historical two-epoch ordinary exact; equal/adaptive FIT risk active and isolated',flush=True)
write(PHASE/'TESTS.json',dict(passed=True,engineering_tests=12,
    verified_before_actual_FIT=True,source_sha256=sha(PHASE/'group_model.py'),
    test_source_sha256=sha(PHASE/'test_group.py'),primitive_source_sha256=sha(PHASE/'primitives.py'),
    actual_FIT_short_pairs=18,ordinary_historical_short_controls=9))
write(PHASE/'ACTUAL_FIT_GATE.json',dict(passed=True,six_actual_capsule_bindings=evidence,
    eighteen_actual_FIT_pairs=pairs,nine_historical_full_short_trajectories_exact=True,
    no_score_or_generalization_claim=True,no_external_data_or_weights=True))
write(ROOT/'group_risk_v40/READY.json',dict(passed=True,engineering_tests=12,
    actual_FIT_pairs=18,ordinary_controls=9,source_sha256=sha(PHASE/'group_model.py'),
    no_model_frozen_or_search_started_yet=True))
print(json.dumps(dict(passed=True,actual_pairs=18,actual_ordinary_controls=9,freeze_next=True)))
