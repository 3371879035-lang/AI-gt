"""FIT-only real-data geometry and exact source controls before freezing."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import importlib.util
import pickle
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import ROOT,read,write,sha
phase=ROOT/'rank_origin_v23';sys.path.insert(0,str(phase))
import rank_model as new
import field_model as raw
source=ROOT/'shared_origin_v22/snapshot/field_model.py'
if sha(source)!=sha(phase/'field_model.py'):raise ValueError('Actual raw source')
spec=importlib.util.spec_from_file_location('actual_field_v22',source);prior=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prior;spec.loader.exec_module(prior)
tiny=dict(trees=8,burn=8,retain=8,thin=1,max_depth=3,min_leaf=16,cut_count=8)
rows=[];start=time.monotonic();plans=read(phase/'DATA_MANIFEST.json')['plans']
with threadpool_limits(1):
    for fold,plan in plans.items():
        d=dict(np.load(plan['inner'],allow_pickle=False));x,y=d['fit_x'],d['fit_y']
        if sha(plan['inner'])!=plan['inner_sha256'] or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Actual identity')
        mapping=new.RankMap(x[:,:22]);z=mapping.transform(x[:,:22])
        a=raw.FieldGeometry(x[:,:22],3,16,8);b=raw.FieldGeometry(z,3,16,8)
        if not np.array_equal(a.masks,b.masks) or [f for f,_ in a.cuts]!=[f for f,_ in b.cuts]:raise ValueError('Hard cut cells changed')
        for name in ('F_time_uniform','F_time_shared','F_direct_uniform'):
            cfg=next(c for c in raw.recommended_configs() if c['id']==name);cfg['sampler']=tiny
            a=raw.create(cfg);b=prior.create(cfg);ra=a.fit(x,y,fixed=1);rb=b.fit(x,y,fixed=1)
            if ra!=rb or not np.array_equal(a.predict(x),b.predict(x)):raise ValueError('Actual raw short trajectory')
        models=[];results=[]
        for name in ('R_time_uniform','R_time_shared','R_time_last'):
            cfg=next(c for c in new.recommended_configs() if c['id']==name);cfg['sampler']=tiny
            m=new.create(cfg);r=m.fit(x,y,selection=object(),fixed=1);models.append(m);results.append(r)
        if models[1].chains[0].bank_sha256!=models[2].chains[0].bank_sha256:raise ValueError('Same decoder bank')
        if models[0].chains[0].burn_state_sha256!=models[1].chains[0].burn_state_sha256 or results[0]['stage_events'][:8]!=results[1]['stage_events'][:8]:raise ValueError('Shared rank burn')
        for m in models:
            if not np.array_equal(m.predict(x)[:,0],x[:,22]) or not np.array_equal(m.predict(x),pickle.loads(pickle.dumps(m)).predict(x)):raise ValueError('OldIron/save-load')
            if m.rank_map.sha256!=mapping.sha256:raise ValueError('Wrong FIT rank map')
        cfg=next(c for c in new.recommended_configs() if c['id']=='R_direct_shared');cfg['sampler']=tiny
        a=new.create(cfg);b=new.create(cfg);q=x.copy();q[:,22:]=np.nan
        ra=a.fit(x,y,fixed=1);rb=b.fit(q,y,selection=object(),fixed=1)
        if ra!=rb or not np.array_equal(a.predict(x),b.predict(q)):raise ValueError('Direct blindness')
        rows.append(dict(fold=fold,actual_data_sha256=sha(plan['inner']),FIT_rows=len(x),hard_FIT_cut_cells_exact=True,
            actual_raw_three_short_controls_exact=True,actual_rank_shared_uniform_burn_exact=True,actual_same_bank_mean_last=True,
            FIT_rank_map_sha256=mapping.sha256,query_truth_opened=False,actual_rank_shared_field_accepts=sum(e['field_accepted'] for e in results[1]['stage_events'])))
        print(dict(fold=fold,actual_FIT_gate_done=True),flush=True)
    plan=plans['dev0'];d=dict(np.load(plan['inner'],allow_pickle=False));x,y=d['fit_x'],d['fit_y']
    cfg=next(c for c in new.recommended_configs() if c['id']=='R_time_shared');m=new.create(cfg);t=time.monotonic();r=m.fit(x,y,fixed=1)
    if sum(e['field_accepted'] for e in r['stage_events'])==0 or max(e['partial_sum_max_error'] for e in r['stage_events'])>1e-10:raise ValueError('Full-budget actual mechanism inactive')
    full=dict(FIT_only=True,full_budget_seconds=time.monotonic()-t,complete_sweeps=len(r['stage_events']),retained_draws=len(m.chains[0].draws),
        field_accepts=sum(e['field_accepted'] for e in r['stage_events']),actual_grows=sum(e['actual_grows'] for e in r['stage_events']),
        actual_prunes=sum(e['actual_prunes'] for e in r['stage_events']),partial_sum_max_error=max(e['partial_sum_max_error'] for e in r['stage_events']),
        final_probability_entropy=r['stage_events'][-1]['field_probability_entropy'],not_score_evidence=True,query_truth_opened=False)
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,rows=rows,source_sha256=sha(phase/'rank_model.py'),raw_source_sha256=sha(phase/'field_model.py'),
    full_budget_FIT_feasibility=full,seconds=time.monotonic()-start,query_truth_opened=False))
print(full)
