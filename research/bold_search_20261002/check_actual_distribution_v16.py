"""Short actual lawful FIT controls, no query targets accessed."""
import importlib.util
import pickle
import sys
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'distribution_origin_v16';sys.path.insert(0,str(phase))
from flow_model import create,recommended_configs
from honest_model import create as forest_create
oldpath=ROOT/'local_linear_origin_v11/snapshot/honest_model.py'
if sha(oldpath)!=read(ROOT/'local_linear_origin_v11/SESSION.json')['sources']['honest_model.py'] or sha(oldpath)!=sha(phase/'honest_model.py'):
    raise ValueError('Actual immutable historical control source changed')
spec=importlib.util.spec_from_file_location('actual_old_density_forest_control',oldpath)
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
rows=[]
for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Audited data changed')
    with np.load(plan['inner'],allow_pickle=False) as data:
        x,y,ids=data['fit_x'],data['fit_y'],data['fit_ids']
    if x.shape[1]!=24 or len(set(ids))!=len(ids):raise ValueError('FIT schema/identity')
    cfg=dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32)
    a=forest_create(cfg);ha=a.fit(x,y,fixed=4,seed=20261002)
    b=old.create(cfg);hb=b.fit(x,y,fixed=4,seed=20261002)
    if not np.array_equal(a.predict(x),b.predict(x)) or ha['curves']!=hb['curves']:
        raise ValueError('Actual short control mismatch')
    direct=create(recommended_configs()[4]);hd=direct.fit(x,y,fixed=4,seed=20261002)
    altered=x.copy();altered[:,22:]=np.nan
    twin=create(recommended_configs()[4]);twin.fit(altered,y,fixed=4,seed=20261002)
    if not np.array_equal(direct.predict(x),direct.predict(altered)) or not np.array_equal(direct.predict(x),twin.predict(altered)):
        raise ValueError('Direct read parent slots')
    residual=create(recommended_configs()[2]);hr=residual.fit(x,y,fixed=4,seed=20261002)
    zero=create(recommended_configs()[2]);zero.fit(x,y,fixed=0,seed=20261002)
    if not np.array_equal(residual.predict(x)[:,0],x[:,22]) or not np.array_equal(zero.predict(x),x[:,22:]):
        raise ValueError('Old Iron/zero epoch parent drift')
    for model,history in ((direct,hd),(residual,hr)):
        row=history['curves'][-1]
        if row['diagnostics']['shape_parameter_motion']<=0 or row['last_epoch_gradient_norm_sums']['affine']<=0:
            raise ValueError('Actual density shape learning absent')
        if not np.isfinite(row['fit_NLL_original_unit']):raise ValueError('NLL nonfinite')
        if not np.array_equal(model.predict(x),pickle.loads(pickle.dumps(model)).predict(x)):
            raise ValueError('Actual save/load mismatch')
    rows.append(dict(fold=fold,data_sha256=plan['inner_sha256'],fit_rows=len(x),
        actual_short_forest_control_exact=True,direct_NaN_parent_blind=True,residual_Iron_exact=True,
        zero_epoch_parent_exact=True,shape_motion_measured=True,saved_model_exact=True,query_labels_accessed=False))
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,folds=rows,no_query_truth_or_original689=True,
      source_sha256=sha(phase/'flow_model.py'),scope='Actual FIT short engineering controls, not performance'))
print(dict(passed=True,actual_FIT_folds=len(rows)))
