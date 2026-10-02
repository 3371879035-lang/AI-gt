"""Short source-bound checks on official FIT only; no query target evaluation."""
import sys
import pickle
import time
import numpy as np
from common import ROOT, read, write, sha
phase = ROOT/'pair_origin_v27'
sys.path.insert(0, str(phase))
import pair_model as pair
import warm_model as warm
import sequential_model as cold

if sha(phase/'warm_model.py') != sha(ROOT/'function_origin_v12/snapshot/warm_model.py'):
    raise ValueError('Actual warm source changed')
if sha(phase/'sequential_model.py') != sha(ROOT/'sequential_origin_v25/snapshot/sequential_model.py'):
    raise ValueError('Actual cold source changed')
plans = read(phase/'DATA_MANIFEST.json')['plans']
rows = []
start = time.monotonic()
for fold, plan in plans.items():
    for key in ('inner','outer','warm_inner','warm_outer','inner_context','outer_context'):
        if sha(plan[key]) != plan[key+'_sha256']:
            raise ValueError('Actual source data/capsule identity')
    d = dict(np.load(plan['warm_inner'], allow_pickle=False))
    x, y = d['fit_x'], d['fit_y']
    if set(d['fit_ids']) & set(d['query_ids']):
        raise ValueError('Row roles overlap')
    for kind, name in [('continue','M_continue'),('expand','M_field_expand')]:
        c = next(c for c in pair.recommended_configs() if c['id']==name)
        actual = warm.create(dict(method='warm_t2', kind=kind, max_steps=16))
        actual.bind_context(plan['inner_context'], plan['inner_context_sha256'])
        if actual.capsule['audit_binding']['data_sha256'] != sha(plan['warm_inner']):
            raise ValueError('Actual audited checkpoint/FIT source binding')
        endpoint = pair.create(dict(c, risk='endpoint'))
        endpoint.bind_context(plan['inner_context'], plan['inner_context_sha256'])
        old = actual.fit(x, y, fixed=2, seed=20261002)
        end = endpoint.fit(x, y, fixed=2, selection=object(), seed=20261002)
        if pair.tensor_hash(actual.models) != pair.tensor_hash(endpoint.models) or not np.array_equal(actual.predict(x), endpoint.predict(x)):
            raise ValueError('Actual endpoint not exact')
        for a,b in zip(old['curves'],end['curves']):
            if a != {k:b[k] for k in a}:
                raise ValueError('Actual endpoint checkpoint not exact')
        m = pair.create(c)
        m.bind_context(plan['inner_context'], plan['inner_context_sha256'])
        result = m.fit(x, y, fixed=2, selection=object(), seed=20261002)
        if not all(e['category_preserved_exact'] and e['FIT_only'] for e in result['stage_events']):
            raise ValueError('Actual partner/category role')
        if not np.array_equal(m.predict(x)[:,0],x[:,22]) or not np.array_equal(m.predict(x),pickle.loads(pickle.dumps(m)).predict(x)):
            raise ValueError('Actual warm inference/source save-load')
        if not result['curves'][-1]['reference_unchanged'] or result['curves'][-1]['mean_expert_delta_RMS'] <= 0:
            raise ValueError('Actual warm state mechanism')
        rows.append(dict(fold=fold,config=name,FIT_rows=len(x),actual_data_sha256=sha(plan['warm_inner']),
                         endpoint_parameters_prediction_complete_curves_exact=True,
                         pair_input_RMS_mean=float(np.mean([e['mixed_raw_RMS'] for e in result['stage_events']])),
                         partner_changed_fraction=float(np.mean([e['partner_changed_fraction'] for e in result['stage_events']])),
                         learned_delta_RMS=result['curves'][-1]['mean_expert_delta_RMS'],
                         reference_unchanged=True,old_Iron_exact=True,save_load_exact=True,query_truth_opened=False))
    d = dict(np.load(plan['inner'], allow_pickle=False))
    x, y = d['fit_x'], d['fit_y']
    c = next(c for c in pair.recommended_configs() if c['id']=='M_direct_uniform')
    old = cold.create(next(c for c in cold.recommended_configs() if c['id']=='S_direct_uniform'))
    endpoint = pair.create(dict(c, risk='endpoint'))
    a = old.fit(x,y,fixed=4,seed=20261002)
    b = endpoint.fit(x,y,fixed=4,selection=object(),seed=20261002)
    if pair.tensor_hash(old.net)!=pair.tensor_hash(endpoint.net):
        raise ValueError('Actual independent endpoint tensor mismatch')
    for ac,bc in zip(a['curves'],b['curves']):
        if ac!={k:bc[k] for k in ac}:
            raise ValueError('Actual independent endpoint curve mismatch')
    m = pair.create(c)
    r = m.fit(x,y,fixed=4,selection=object(),seed=20261002)
    if m.initial_state_sha256!=old.initial_state_sha256 or m.preprocessing_sha256!=old.preprocessing_sha256:
        raise ValueError('Actual direct paired initialization')
    q=x.copy();q[:,22:]=np.nan
    if not np.array_equal(m.predict(x),m.predict(q)) or not np.array_equal(m.predict(x),pickle.loads(pickle.dumps(m)).predict(x)):
        raise ValueError('Actual direct parent leak or save/load')
    rows.append(dict(fold=fold,config=c['id'],FIT_rows=len(x),actual_data_sha256=sha(plan['inner']),
                     actual_V25_endpoint_tensor_curves_exact=True,actual_parameter_initialization_exact=True,
                     pair_input_RMS_mean=float(np.mean([e['mixed_raw_RMS'] for e in r['stage_events']])),
                     partner_changed_fraction=float(np.mean([e['partner_changed_fraction'] for e in r['stage_events']])),
                     parent_NaN_slots_ignored=True,save_load_exact=True,query_truth_opened=False))
    print(dict(fold=fold,actual_FIT_gate_passed=True),flush=True)
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,rows=rows,query_truth_opened=False,
    source_sha256=sha(phase/'pair_model.py'),actual_warm_source_sha256=sha(phase/'warm_model.py'),
    actual_cold_source_sha256=sha(phase/'sequential_model.py'),seconds=time.monotonic()-start,
    engineering_not_promotion=True))
print(dict(actual_gate_passed=True,seconds=time.monotonic()-start))
