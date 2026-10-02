"""Before independent freeze: real FIT-only exposure and mechanism checks."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
import pickle
import time
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'sequential_origin_v25';sys.path.insert(0,str(phase))
import sequential_model as m
plans=read(phase/'DATA_MANIFEST.json')['plans'];start=time.monotonic();rows=[]
for fold,plan in plans.items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Data identity')
    d=dict(np.load(plan['inner'],allow_pickle=False));x=d['fit_x'];y=d['fit_y']
    if set(d['fit_ids'])&set(d['query_ids']):raise ValueError('FIT identity overlap')
    for origin in ('time','direct'):
        controls=[]; histories=[]
        for mode in ('uniform','sparse','reuse'):
            cfg=next(c for c in m.recommended_configs() if c['id']==f'S_{origin}_{mode}')
            a=m.create(cfg);h=a.fit(x,y,selection=object(),fixed=4)
            controls.append(a);histories.append(h)
            if not np.array_equal(a.predict(x),pickle.loads(pickle.dumps(a)).predict(x)):raise ValueError('Save-load')
            if origin=='time' and not np.array_equal(a.predict(x)[:,0],x[:,22]):raise ValueError('Iron')
            if origin=='direct':
                q=x.copy();q[:,22:]=np.nan
                if not np.array_equal(a.predict(x),a.predict(q)):raise ValueError('Parent blindness')
        if len({a.initial_state_sha256 for a in controls})!=1 or len({a.preprocessing_sha256 for a in controls})!=1:raise ValueError('Paired initialization')
        if any(len(h['stage_events'])!=4 for h in histories):raise ValueError('Exposure')
        for mode,h in zip(('uniform','sparse','reuse'),histories):
            if mode!='uniform' and (sum(e['mask_gradient_norm'] for e in h['stage_events'])<=0 or h['curves'][-1]['mask_motion_RMS']<=0):raise ValueError('Mask path inactive')
        rows.append(dict(fold=fold,origin=origin,FIT_rows=len(x),actual_data_sha256=sha(plan['inner']),
            paired_initialization_exact=True,paired_exposure=4,save_load_exact=True,oldIron_or_direct_NaN_blind=True,
            actual_mask_motion=[h['curves'][-1]['mask_motion_RMS'] for h in histories],query_truth_opened=False))
    print(dict(fold=fold,actual_FIT_gate_passed=True),flush=True)
cfg=next(c for c in m.recommended_configs() if c['id']=='S_time_reuse')
a=m.create(cfg);startfull=time.monotonic();h=a.fit(x,y,selection=object(),fixed=120)
if len(h['stage_events'])!=120 or h['curves'][-1]['parameters_RMS_motion']<=0:raise ValueError('Full budget feasibility')
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,rows=rows,source_sha256=sha(phase/'sequential_model.py'),
    full_budget_FIT_feasibility=dict(epochs=120,seconds=time.monotonic()-startfull,FIT_rows=len(x),
        mask_motion=h['curves'][-1]['mask_motion_RMS'],parameter_motion=h['curves'][-1]['parameters_RMS_motion'],floor_fraction=h['curves'][-1]['floor_fraction'],not_score_evidence=True),
    query_truth_opened=False,seconds=time.monotonic()-start))
print(dict(actual_gate_passed=True,full_budget_seconds=time.monotonic()-startfull))
