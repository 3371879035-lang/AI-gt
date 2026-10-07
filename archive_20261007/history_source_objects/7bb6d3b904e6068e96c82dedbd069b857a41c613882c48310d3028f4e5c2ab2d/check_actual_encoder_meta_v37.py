import sys
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'encoder_meta_origin_v37';sys.path.insert(0,str(phase))
from meta_model import Model,state_hash,episode_indices
records=[]
for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Data source')
    with np.load(plan['inner'],allow_pickle=False) as z:
        x,y,ids,qx,qids=[z[k].copy() for k in ('fit_x','fit_y','fit_ids','query_x','query_ids')]
    history=[]
    for mode in ('episodic','head_adapt','encoder_adapt','encoder_adapt_pc'):
        c=next(dict(c) for c in read(phase/'GRAMMAR.json') if c['method']=='encoder_meta' and c['origin']=='dual' and c['mechanism']==mode)
        m=Model(c);m.bind_ids(ids,qids);h=m.fit(x,y,fixed=1,selection=object())
        history.append(h)
        if not np.isfinite(m.predict(qx[:9])).all() or h['stage_events'][0]['meta_gradient_norm']<=0:
            raise ValueError('Actual full meta-gradient')
        before=state_hash(m.net.state_dict());s,q=episode_indices(ids,20261002,1)
        a,w,u,d=m.conditioned(dict(m.net.named_parameters()),x[s],y[s],False)
        yp=y.copy();yp[q]*=1.7
        b,v,z,e=m.conditioned(dict(m.net.named_parameters()),x[s],yp[s],False)
        if state_hash(a)!=state_hash(b) or not np.array_equal(w.detach().numpy(),v.detach().numpy()) or not np.array_equal(u,z):
            raise ValueError('Meta-query target entered support conditioning')
        if state_hash(m.net.state_dict())!=before:raise ValueError('Inference changed global initialization')
    if len({h['stage_events'][0]['actual_episode_role_sha256'] for h in history})!=1:
        raise ValueError('Paired episode budget/actual roles')
    if len({h['curves'][0]['initialization_sha256'] for h in history})!=1:
        raise ValueError('Paired parameter initialization')
    records.append(dict(fold=fold,FIT_rows=len(x),source_sha256=sha(phase/'meta_model.py'),
        actual_four_mode_episode_and_initial_tensors_equal=True,second_order_gradients_finite=True,
        actual_support_metaquery_label_isolation=True,inference_initialization_unchanged=True,
        query_truth_read=False))
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,actual_three_fold_checks=records,
    actual_four_mode_fits=12,engineering_not_score_evidence=True))
print(dict(passed=True,actual_fits=12))
