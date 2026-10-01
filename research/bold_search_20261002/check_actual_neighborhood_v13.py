"""FIT-only short engineering controls on real audited own-FIT contexts."""
import importlib.util
import sys
import numpy as np
from common import ROOT,read,write,sha

phase=ROOT/'neighborhood_origin_v13'
old=ROOT/'function_origin_v12'
sys.path.insert(0,str(phase))
from warm_model import create as current_create
from risk_model import create as risk_create
spec=importlib.util.spec_from_file_location('actual_previous_warm',old/'snapshot/warm_model.py')
previous=importlib.util.module_from_spec(spec);sys.modules[spec.name]=previous;spec.loader.exec_module(previous)
plans=read(phase/'DATA_MANIFEST.json')['plans'];rows=[]
for fold in ('dev0','dev1','dev2'):
    plan=plans[fold]
    if sha(plan['warm_inner'])!=plan['warm_inner_sha256'] or sha(plan['inner_context'])!=plan['inner_context_sha256']:
        raise ValueError('Changed audited input')
    with np.load(plan['warm_inner'],allow_pickle=False) as bank:
        x=bank['fit_x'];y=bank['fit_y'];q=bank['query_x']
    cfg=dict(method='warm_t2',kind='expand',max_steps=2)
    a=previous.create(cfg);b=current_create(cfg)
    for m in (a,b):m.bind_context(plan['inner_context'],plan['inner_context_sha256'])
    ha=a.fit(x,y,fixed=2,seed=20261002);hb=b.fit(x,y,fixed=2,seed=20261002)
    if ha['curves']!=hb['curves'] or not np.array_equal(a.predict(q),b.predict(q)):
        raise ValueError('Actual unchanged ordinary source differs')
    s=risk_create(dict(method='risk_t2',kind='expand',risk='sam',rho=.05,max_steps=2))
    s.bind_context(plan['inner_context'],plan['inner_context_sha256'])
    hs=s.fit(x,y,fixed=2,seed=20261002);p=s.predict(q)
    if not np.array_equal(p[:,0],q[:,22]) or not np.isfinite(p).all() or np.any(p<=0):
        raise ValueError('SAM full formula/Iron invalid')
    if not hs['curves'][-1]['all_perturbations_restored_exact'] or hs['curves'][0]['mean_expert_delta_RMS']!=0:
        raise ValueError('SAM start or restoration invalid')
    rows.append(dict(fold=fold,ordinary_short_actual_prediction_and_full_curve_exact=True,
                     SAM_start_exact=True,SAM_old_Iron_exact=True,SAM_restores_exact=True,
                     real_FIT_rows=len(x),query_rows=len(q),query_targets_read=False,
                     source_sha256=sha(phase/'risk_model.py'),context_sha256=plan['inner_context_sha256']))
    print(fold+' actual short control exact, new risk checked',flush=True)
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,folds=rows,
      query_targets_or_original689_not_read=True,engineering_not_new_validation_evidence=True))
