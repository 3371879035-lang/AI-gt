"""Actual FIT-only tests: no selection/query target evaluation before freeze."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import importlib.util
import pickle
import sys
import time
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'channel_origin_v26';sys.path.insert(0,str(phase))
import channel_model as new
import sequential_model as old
path=ROOT/'sequential_origin_v25/snapshot/sequential_model.py'
if sha(path)!=sha(phase/'sequential_model.py'):raise ValueError('Actual LN source')
spec=importlib.util.spec_from_file_location('actual_V25',path);prior=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prior;spec.loader.exec_module(prior)
rows=[];start=time.monotonic();plans=read(phase/'DATA_MANIFEST.json')['plans']
for fold,plan in plans.items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Data identity')
    d=dict(np.load(plan['inner'],allow_pickle=False));x,y=d['fit_x'],d['fit_y']
    if set(d['fit_ids'])&set(d['query_ids']):raise ValueError('FIT/query IDs')
    old_controls={}
    for origin in ('time','direct'):
        for mode in ('uniform','sparse'):
            c=next(c for c in old.recommended_configs() if c['id']==f'S_{origin}_{mode}')
            a=old.create(c);b=prior.create(c);ra=a.fit(x,y,fixed=4);rb=b.fit(x,y,selection=object(),fixed=4)
            if ra!=rb or not np.array_equal(a.predict(x),b.predict(x)):raise ValueError('Actual parent short training')
            old_controls[(origin,mode)]=a
    for c in new.recommended_configs():
        a=new.create(c);r=a.fit(x,y,selection=object(),fixed=4)
        control=old_controls[(c['origin'],c['mode'])]
        if a.initial_state_sha256!=control.initial_state_sha256 or a.preprocessing_sha256!=control.preprocessing_sha256:raise ValueError('Actual common initialization')
        if not np.array_equal(a.predict(x),pickle.loads(pickle.dumps(a)).predict(x)):raise ValueError('Actual save-load')
        if c['origin']=='time' and not np.array_equal(a.predict(x)[:,0],x[:,22]):raise ValueError('Iron')
        if c['origin']=='direct':
            q=x.copy();q[:,22:]=np.nan
            if not np.array_equal(a.predict(x),a.predict(q)):raise ValueError('Direct parent blind')
        if c['mode']=='sparse' and sum(e['mask_gradient_norm'] for e in r['stage_events'])<=0:raise ValueError('Actual mask gradients')
        before=old.state_hash(dict(a.net.named_buffers()));p=a.predict(x)
        np.testing.assert_allclose(p,np.concatenate([a.predict(x[:7]),a.predict(x[7:])]),rtol=0,atol=1e-10)
        if before!=old.state_hash(dict(a.net.named_buffers())):raise ValueError('Query changed stats')
        rows.append(dict(fold=fold,config=c['id'],FIT_rows=len(x),actual_data_sha256=sha(plan['inner']),
            actual_parent_linear_affine_initialization_exact=True,actual_V25_four_short_trajectories_exact=True,
            FIT_statistics=r['curves'][-1]['normalization'],mask_motion=r['curves'][-1]['mask_motion_RMS'],
            save_load_exact=True,query_partition_invariance=True,oldIron_or_directNaN_exact=True,query_truth_opened=False))
    print(dict(fold=fold,actual_FIT_gate_passed=True),flush=True)
c=next(c for c in new.recommended_configs() if c['id']=='N_time_sparse_all');a=new.create(c);fullstart=time.monotonic();r=a.fit(x,y,selection=object(),fixed=120)
if len(r['stage_events'])!=120 or r['curves'][-1]['parameters_RMS_motion']<=0:raise ValueError('Full-budget mechanism')
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,rows=rows,source_sha256=sha(phase/'channel_model.py'),
    full_budget_FIT_feasibility=dict(epochs=120,seconds=time.monotonic()-fullstart,FIT_rows=len(x),
        FIT_statistics=r['curves'][-1]['normalization'],mask_motion=r['curves'][-1]['mask_motion_RMS'],
        parameter_motion=r['curves'][-1]['parameters_RMS_motion'],floor_fraction=r['curves'][-1]['floor_fraction'],not_score_evidence=True),
    query_truth_opened=False,seconds=time.monotonic()-start))
print(dict(actual_gate_passed=True,full_budget_seconds=time.monotonic()-fullstart))
