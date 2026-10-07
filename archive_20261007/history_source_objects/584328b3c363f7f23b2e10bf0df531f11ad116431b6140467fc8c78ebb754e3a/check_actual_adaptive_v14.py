"""FIT-only real controls before independently freezing scale-aware risk."""
import importlib.util
import sys
import numpy as np
from common import ROOT,read,write,sha

phase=ROOT/'adaptive_origin_v14';old=ROOT/'neighborhood_origin_v13'
sys.path.insert(0,str(phase))
from risk_model import create as current_create
from adaptive_model import create as adaptive_create
spec=importlib.util.spec_from_file_location('actual_previous_SAM',old/'snapshot/risk_model.py')
previous=importlib.util.module_from_spec(spec);sys.modules[spec.name]=previous;spec.loader.exec_module(previous)
plans=read(phase/'DATA_MANIFEST.json')['plans'];rows=[]
clean=lambda curves:[{k:v for k,v in c.items() if k!='epoch_optimizer_seconds'} for c in curves]
for fold in ('dev0','dev1','dev2'):
    plan=plans[fold]
    with np.load(plan['warm_inner'],allow_pickle=False) as bank:
        x=bank['fit_x'];y=bank['fit_y'];q=bank['query_x']
    cfg=dict(method='risk_t2',kind='expand',risk='sam',rho=.05,max_steps=2)
    a=previous.create(cfg);b=current_create(cfg)
    for m in (a,b):m.bind_context(plan['inner_context'],plan['inner_context_sha256'])
    ha=a.fit(x,y,fixed=2,seed=20261002);hb=b.fit(x,y,fixed=2,seed=20261002)
    if clean(ha['curves'])!=clean(hb['curves']) or not np.array_equal(a.predict(q),b.predict(q)):
        raise ValueError('Actual unchanged SAM trajectory differs')
    model=adaptive_create(dict(method='adaptive_t2',kind='expand',risk='asam',rho=.05,max_steps=2))
    model.bind_context(plan['inner_context'],plan['inner_context_sha256'])
    h=model.fit(x,y,fixed=2,seed=20261002);p=model.predict(q)
    if not np.array_equal(p[:,0],q[:,22]) or not np.isfinite(p).all() or np.any(p<=0):raise ValueError('Full formula/Iron invalid')
    if not h['curves'][-1]['all_perturbations_restored_exact'] or abs(h['curves'][-1]['epoch_normalized_neighborhood_radius']-.05)>1e-7:
        raise ValueError('Actual adaptive geometry/restore invalid')
    rows.append(dict(fold=fold,source_sha256=sha(phase/'adaptive_model.py'),
         actual_SAM_short_control_numerical_trajectory_exact=True,only_elapsed_timing_excluded=True,
         adaptive_start_exact=True,normalized_radius_actual=True,old_Iron_exact=True,
         query_targets_read=False,context_sha256=plan['inner_context_sha256']))
    print(fold+' actual SAM control exact and adaptive mechanism checked',flush=True)
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,folds=rows,
    engineering_not_new_validation_evidence=True,query_targets_or_original689_not_read=True))
