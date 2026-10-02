"""Three actual FIT gates; no inner-query labels opened."""
import importlib.util
import pickle
import sys
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'disjoint_origin_v19';sys.path.insert(0,str(phase))
from disjoint_model import create,recommended_configs,roles
from honest_model import create as forest_create
oldpath=ROOT/'local_linear_origin_v11/snapshot/honest_model.py'
if sha(oldpath)!=read(ROOT/'local_linear_origin_v11/SESSION.json')['sources']['honest_model.py'] or sha(oldpath)!=sha(phase/'honest_model.py'):raise ValueError('Historical source changed')
spec=importlib.util.spec_from_file_location('actual_old_disjoint_forest',oldpath);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
rows=[]
for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Audited data changed')
    with np.load(plan['inner'],allow_pickle=False) as data:x,y,ids=data['fit_x'],data['fit_y'],data['fit_ids']
    cfg=dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32)
    a=forest_create(cfg);ha=a.fit(x,y,fixed=4,seed=20261002);b=old.create(cfg);hb=b.fit(x,y,fixed=4,seed=20261002)
    if not np.array_equal(a.predict(x),b.predict(x)) or ha['curves']!=hb['curves']:raise ValueError('Actual historical control differs')
    self_model=create(recommended_configs()[0]);hs=self_model.fit(x,y,fixed=1,seed=20261002)
    disjoint=create(recommended_configs()[1]);hd=disjoint.fit(x,y,fixed=1,seed=20261002)
    local=create(recommended_configs()[2]);hl=local.fit(x,y,fixed=1,seed=20261002)
    for aH,bH,cH in zip(self_model.heads,disjoint.heads,local.heads):
        if aH[0]['rules']!=bH[0]['rules'] or bH[0]['rules']!=cH[0]['rules']:raise ValueError('Matched dictionaries differ')
        if len(aH[0]['estimation_indices'])!=len(bH[0]['estimation_indices']):raise ValueError('Matched label budget differs')
        if set(ids[bH[0]['generation_indices']])&set(ids[bH[0]['estimation_indices']]):raise ValueError('Actual ID role overlap')
        if not np.array_equal(bH[0]['local_coef'],cH[0]['coef']):raise ValueError('Matched local starting responses differ')
    A,E=roles(len(x),20261002)[0];changed=y.copy();changed[E,1]*=1.01
    perturbed=create(recommended_configs()[1]);perturbed.fit(x,changed,fixed=1,seed=20261002)
    if disjoint.heads[0][0]['rules']!=perturbed.heads[0][0]['rules']:raise ValueError('Estimator labels changed generator')
    direct=create(recommended_configs()[5]);direct.fit(x,y,fixed=1,seed=20261002)
    altered=x.copy();altered[:,22:]=np.nan;twin=create(recommended_configs()[5]);twin.fit(altered,y,fixed=1,seed=20261002)
    if not np.array_equal(direct.predict(altered),direct.predict(x)) or not np.array_equal(twin.predict(altered),direct.predict(x)):raise ValueError('Direct reads parent')
    zero=create(recommended_configs()[1]);zero.fit(x,y,fixed=0)
    if not np.array_equal(zero.predict(x),x[:,22:]) or not np.array_equal(disjoint.predict(x)[:,0],x[:,22]):raise ValueError('Parent/Iron drift')
    for model in (self_model,disjoint,local,direct):
        if not np.array_equal(model.predict(x),pickle.loads(pickle.dumps(model)).predict(x)):raise ValueError('Save/load differs')
    rows.append(dict(fold=fold,fit_rows=len(x),actual_short_forest_control_exact=True,
        data_sha256=plan['inner_sha256'],actual_true_ID_roles_disjoint=True,equal_head_unique_row_budget=len(x)//2,
        same_actual_dictionary_and_local_responses_exact=True,estimator_label_perturbation_generator_unchanged=True,
        odd_row_generator_only=len(x)%2,direct_NaN_parent_blind=True,zero_parent_and_Time_Iron_exact=True,
        saved_inference_exact=True,query_labels_accessed=False))
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,folds=rows,no_query_truth_or_original689=True,
    source_sha256=sha(phase/'disjoint_model.py'),utility_sha256=sha(phase/'rule_ops.py'),scope='Actual FIT engineering, not score evidence'))
print(dict(passed=True,actual_FIT_folds=len(rows)))
