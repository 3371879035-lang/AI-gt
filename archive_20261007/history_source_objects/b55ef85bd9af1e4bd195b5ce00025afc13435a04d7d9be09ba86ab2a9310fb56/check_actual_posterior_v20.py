"""Actual FIT-only controls and posterior pairing before independent freeze."""
import importlib.util
import pickle
import sys
import time
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'posterior_origin_v20';sys.path.insert(0,str(phase))
import posterior_model as new
import honest_model as current
old_path=ROOT/'local_linear_origin_v11/snapshot/honest_model.py'
if sha(old_path)!=sha(phase/'honest_model.py'):raise ValueError('Actual strong source mismatch')
spec=importlib.util.spec_from_file_location('actual_old_forest',old_path);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
plans=read(phase/'DATA_MANIFEST.json')['plans'];rows=[];start=time.monotonic()
tiny=dict(trees=8,burn=8,retain=8,thin=1,max_depth=3,min_leaf=16,cut_count=8)
for fold,plan in plans.items():
    d=dict(np.load(plan['inner'],allow_pickle=False));x,y=d['fit_x'],d['fit_y']
    if sha(plan['inner'])!=plan['inner_sha256'] or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Actual data identity')
    cfg=dict(method='honest_forest',target_scope='time',max_steps=32)
    a=current.create(cfg);b=old.create(cfg);ra=a.fit(x,y,fixed=4,seed=20261002);rb=b.fit(x,y,fixed=4,seed=20261002)
    if not np.array_equal(a.predict(x),b.predict(x)) or ra['curves']!=rb['curves']:raise ValueError('Short actual strong control')
    models=[];results=[]
    for name in ('B_time_mean','B_time_last','B_time_fixed','B_time_predictive_median'):
        cfg=next(c for c in new.recommended_configs() if c['id']==name);cfg['sampler']=tiny
        m=new.create(cfg);r=m.fit(x,y,fixed=1);models.append(m);results.append(r)
    if len({models[i].chains[0].bank_sha256 for i in (0,1,3)})!=1:raise ValueError('Actual mean/last/median chain changed')
    if models[0].chains[0].burn_state_sha256!=models[2].chains[0].burn_state_sha256:raise ValueError('Actual fixed topology burn-in changed')
    for m in models:
        if not np.array_equal(m.predict(x)[:,0],x[:,22]) or not np.array_equal(m.predict(x),pickle.loads(pickle.dumps(m)).predict(x)):raise ValueError('Actual old Iron/save-load')
    cfg=next(c for c in new.recommended_configs() if c['id']=='B_direct_mean');cfg['sampler']=tiny
    direct=new.create(cfg);altered=new.create(cfg);q=x.copy();q[:,22:]=np.nan
    rd=direct.fit(x,y,fixed=1);rn=altered.fit(q,y,selection=('invalid',object()),fixed=1)
    if rd['stage_events']!=rn['stage_events'] or not np.array_equal(direct.predict(x),altered.predict(q)):raise ValueError('Actual direct parent blind')
    rows.append(dict(fold=fold,data_sha256=sha(plan['inner']),fit_rows=len(x),actual_short_strong_control_exact=True,
        same_actual_chain_bank_exact=True,same_actual_burn_state_exact=True,Time_old_Iron_exact=True,direct_NaN_parent_blind=True,
        actual_tiny_sampling_grows=sum(t['actual_grows'] for t in results[0]['stage_events']),
        actual_tiny_sampling_prunes=sum(t['actual_prunes'] for t in results[0]['stage_events']),query_truth_opened=False))
    print(dict(fold=fold,FIT_engineering_done=True),flush=True)
# A single prespecified full budget FIT-only benchmark checks feasibility, not score.
first=next(iter(plans.values()));d=dict(np.load(first['inner'],allow_pickle=False))
cfg=next(c for c in new.recommended_configs() if c['id']=='B_time_mean');m=new.create(cfg)
t=time.monotonic();r=m.fit(d['fit_x'],d['fit_y'],fixed=1)
benchmark=dict(seconds=time.monotonic()-t,sweeps=len(r['stage_events']),retained_draws=len(m.chains[0].draws),
    actual_grows=sum(t['actual_grows'] for t in r['stage_events']),actual_prunes=sum(t['actual_prunes'] for t in r['stage_events']),
    maximum_partial_sum_error=max(t['partial_sum_max_error'] for t in r['stage_events']),query_truth_opened=False)
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,folds=rows,full_FIT_budget_benchmark=benchmark,
    source_sha256=sha(phase/'posterior_model.py'),seconds=time.monotonic()-start,no_query_truth_or_original689=True,
    short_budgets_are_engineering_not_scientific_configs=True,scope='Actual FIT engineering, not score evidence'))
print(dict(passed=True,actual_FIT_folds=len(rows),full_budget=benchmark))
