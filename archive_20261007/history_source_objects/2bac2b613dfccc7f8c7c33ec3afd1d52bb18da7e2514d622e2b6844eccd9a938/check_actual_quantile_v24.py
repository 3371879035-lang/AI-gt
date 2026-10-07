"""FIT-only real-data engineering, no owninner or outer metric access."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import importlib.util
import sys
import time
import pickle
import numpy as np
from threadpoolctl import threadpool_limits
from common import ROOT,read,write,sha
phase=ROOT/'quantile_origin_v24';sys.path.insert(0,str(phase))
import quantile_model as new
import field_model as raw
import rank_model as rank
priors={}
for name,priorphase in [('field_model','shared_origin_v22'),('rank_model','rank_origin_v23')]:
    path=ROOT/priorphase/'snapshot'/f'{name}.py'
    if sha(path)!=sha(phase/f'{name}.py'):raise ValueError('Actual Gaussian source')
    spec=importlib.util.spec_from_file_location('actual_'+name,path);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);priors[name]=module
tiny=dict(trees=8,burn=8,retain=8,thin=1,max_depth=3,min_leaf=16,cut_count=8)
rows=[];start=time.monotonic();plans=read(phase/'DATA_MANIFEST.json')['plans']
with threadpool_limits(1):
    for fold,plan in plans.items():
        d=dict(np.load(plan['inner'],allow_pickle=False));x,y=d['fit_x'],d['fit_y']
        if sha(plan['inner'])!=plan['inner_sha256'] or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Actual identity')
        for name,module,prior in [('F_time_uniform',raw,priors['field_model']),('F_direct_uniform',raw,priors['field_model']),('R_time_uniform',rank,priors['rank_model']),('R_direct_uniform',rank,priors['rank_model'])]:
            cfg=next(c for c in module.recommended_configs() if c['id']==name);cfg['sampler']=tiny
            a=module.create(cfg);b=prior.create(cfg);ra=a.fit(x,y,fixed=1);rb=b.fit(x,y,fixed=1)
            if ra!=rb or not np.array_equal(a.predict(x),b.predict(x)):raise ValueError('Actual Gaussian short trajectory')
        models=[];results=[]
        for name in ('Q_time_rank','Q_time_last','Q_time_median'):
            cfg=next(c for c in new.recommended_configs() if c['id']==name);cfg['sampler']=tiny
            m=new.create(cfg);r=m.fit(x,y,selection=object(),fixed=1);models.append(m);results.append(r)
        if len({m.chains[0].bank_sha256 for m in models})!=1:raise ValueError('Same Laplace decoder bank')
        for m in models:
            if not np.array_equal(m.predict(x)[:,0],x[:,22]) or not np.array_equal(m.predict(x),pickle.loads(pickle.dumps(m)).predict(x)):raise ValueError('OldIron/save-load')
        cfg=next(c for c in new.recommended_configs() if c['id']=='Q_direct_rank');cfg['sampler']=tiny
        a=new.create(cfg);b=new.create(cfg);q=x.copy();q[:,22:]=np.nan
        ra=a.fit(x,y,fixed=1);rb=b.fit(q,y,selection=object(),fixed=1)
        if ra!=rb or not np.array_equal(a.predict(x),b.predict(q)):raise ValueError('Direct blindness')
        events=results[0]['stage_events']
        rows.append(dict(fold=fold,actual_data_sha256=sha(plan['inner']),FIT_rows=len(x),actual_four_Gaussian_short_controls_exact=True,
            actual_three_decoders_same_bank=True,oldIron_exact=True,actual_direct_NaN_parent_blind=True,save_load_exact=True,
            sigma_motion=sum(e['sigma_absolute_change'] for e in events),latent_motion=sum(e['latent_L1_mean_change'] for e in events),
            query_truth_opened=False))
        print(dict(fold=fold,actual_FIT_gate_done=True),flush=True)
    plan=plans['dev0'];d=dict(np.load(plan['inner'],allow_pickle=False));x,y=d['fit_x'],d['fit_y']
    cfg=next(c for c in new.recommended_configs() if c['id']=='Q_time_rank');m=new.create(cfg);t=time.monotonic();r=m.fit(x,y,fixed=1)
    events=r['stage_events'];c=m.chains[0]
    if sum(e['actual_grows'] for e in events)==0 or sum(e['latent_L1_mean_change'] for e in events)<=0 or sum(e['sigma_absolute_change'] for e in events)<=0 or max(e['partial_sum_max_error'] for e in events)>1e-10:raise ValueError('Actual augmented mechanism inactive')
    full=dict(FIT_only=True,full_budget_seconds=time.monotonic()-t,complete_sweeps=len(events),retained_draws=len(c.draws),
        actual_grows=sum(e['actual_grows'] for e in events),actual_prunes=sum(e['actual_prunes'] for e in events),
        sigma_motion=sum(e['sigma_absolute_change'] for e in events),latent_motion=sum(e['latent_L1_mean_change'] for e in events),
        latent_min=min(e['latent_min'] for e in events),partial_sum_max_error=max(e['partial_sum_max_error'] for e in events),
        bank_sha256=c.bank_sha256,not_score_evidence=True,query_truth_opened=False)
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,rows=rows,source_sha256=sha(phase/'quantile_model.py'),
    full_budget_FIT_feasibility=full,seconds=time.monotonic()-start,query_truth_opened=False))
print(full)
