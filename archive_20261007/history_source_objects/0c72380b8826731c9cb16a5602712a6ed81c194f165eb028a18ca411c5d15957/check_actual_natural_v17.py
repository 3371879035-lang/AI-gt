"""Actual FIT-only parameter-tree controls before immutable freeze."""
import importlib.util
import pickle
import sys
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'natural_origin_v17';sys.path.insert(0,str(phase))
from natural_model import create,recommended_configs
from honest_model import create as forest_create
oldpath=ROOT/'local_linear_origin_v11/snapshot/honest_model.py'
if sha(oldpath)!=read(ROOT/'local_linear_origin_v11/SESSION.json')['sources']['honest_model.py'] or sha(oldpath)!=sha(phase/'honest_model.py'):raise ValueError('Historical source changed')
spec=importlib.util.spec_from_file_location('actual_old_natural_forest_control',oldpath)
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
rows=[]
for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Audited data changed')
    with np.load(plan['inner'],allow_pickle=False) as data:x,y,ids=data['fit_x'],data['fit_y'],data['fit_ids']
    cfg=dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32)
    a=forest_create(cfg);ha=a.fit(x,y,fixed=4,seed=20261002)
    b=old.create(cfg);hb=b.fit(x,y,fixed=4,seed=20261002)
    if not np.array_equal(a.predict(x),b.predict(x)) or ha['curves']!=hb['curves']:raise ValueError('Actual old control differs')
    direct=create(recommended_configs()[3]);hd=direct.fit(x,y,fixed=4,seed=20261002)
    altered=x.copy();altered[:,22:]=np.nan;twin=create(recommended_configs()[3]);twin.fit(altered,y,fixed=4,seed=20261002)
    if not np.array_equal(direct.predict(x),direct.predict(altered)) or not np.array_equal(direct.predict(x),twin.predict(altered)):raise ValueError('Direct read parent')
    residual=create(recommended_configs()[0]);hr=residual.fit(x,y,fixed=4,seed=20261002)
    ordinary=create(recommended_configs()[1]);ho=ordinary.fit(x,y,fixed=4,seed=20261002)
    if hr['curves'][0]['fit_NLL_original_unit']!=ho['curves'][0]['fit_NLL_original_unit']:raise ValueError('Paired initial density differs')
    if np.array_equal(residual.predict(x),ordinary.predict(x)):raise ValueError('Natural/ordinary actual fields produced no distinct update')
    zero=create(recommended_configs()[0]);zero.fit(x,y,fixed=0,seed=20261002)
    if not np.array_equal(zero.predict(x),x[:,22:]) or not np.array_equal(residual.predict(x)[:,0],x[:,22]):raise ValueError('Parent zero/Iron drift')
    for model,history in ((direct,hd),(residual,hr)):
        diag=history['curves'][-1]['diagnostics']
        if diag['accepted_stage_count']<=0 or diag['latest_stage']['location_update_RMS']<=0 or diag['latest_stage']['scale_update_RMS']<=0:raise ValueError('Actual coordinate updates absent')
        if not np.array_equal(model.predict(x),pickle.loads(pickle.dumps(model)).predict(x)):raise ValueError('Save/load differs')
    rows.append(dict(fold=fold,fit_rows=len(x),data_sha256=plan['inner_sha256'],actual_short_control_exact=True,
        direct_NaN_parent_blind=True,zero_parent_exact=True,Time_Iron_exact=True,actual_location_scale_updates=True,
        ordinary_natural_pair_distinct=True,query_labels_accessed=False,saved_model_exact=True))
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,folds=rows,no_query_truth_or_original689=True,
    source_sha256=sha(phase/'natural_model.py'),scope='Actual FIT engineering, not score evidence'))
print(dict(passed=True,actual_FIT_folds=len(rows)))
