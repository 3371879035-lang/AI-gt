import sys,time
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'role_origin_v36';sys.path.insert(0,str(phase))
from role_model import Model,roles,train_representation,state_hash
records=[]
for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Actual source')
    with np.load(plan['inner'],allow_pickle=False) as z:
        x,y,ids,qx,qids=[z[k].copy() for k in ('fit_x','fit_y','fit_ids','query_x','query_ids')]
    histories=[];preds=[]
    for mode in ('self_estimate','disjoint_estimate'):
        c=next(dict(c) for c in read(phase/'GRAMMAR.json') if c['method']=='role_adaptation' and c['origin']=='dual' and c['mechanism']==mode)
        m=Model(c);m.bind_ids(ids,qids);h=m.fit(x,y,fixed=2,selection=object())
        histories.append(h);preds.append(m.predict(qx[:9]))
    if histories[0]['stage_events']!=histories[1]['stage_events']:raise ValueError('Paired source trajectories')
    if histories[0]['curves'][-1]['representation_state_hashes']!=histories[1]['curves'][-1]['representation_state_hashes']:
        raise ValueError('Paired source tensors')
    if np.array_equal(preds[0],preds[1]):raise ValueError('Estimator roles inactive')
    a,e=roles(ids,20261002);r1=train_representation(x[a],y[a],20261002,2);perturbed=y.copy();perturbed[e]*=1.7
    r2=train_representation(x[a],perturbed[a],20261002,2)
    if state_hash(r1['net'].state_dict())!=state_hash(r2['net'].state_dict()) or r1['pre'].digest()!=r2['pre'].digest():
        raise ValueError('Other-role labels moved representation')
    records.append(dict(fold=fold,data_sha256=plan['inner_sha256'],FIT_rows=len(x),
        self_disjoint_source_trajectories_exact=True,other_role_label_perturbation_source_exact=True,
        source_and_head_actual_ID_roles_disjoint=True,querytruth_accessed=False))
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,actual_three_fold_checks=records,engineering_only=True))
print(dict(passed=True,actual_role_pairs=3,actual_label_isolation_pairs=3))
