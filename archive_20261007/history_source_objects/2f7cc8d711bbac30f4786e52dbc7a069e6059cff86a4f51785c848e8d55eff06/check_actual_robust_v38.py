import sys,pickle
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'robust_origin_v38';sys.path.insert(0,str(phase))
from robust_model import Model,state_hash
records=[]
for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Data source')
    with np.load(plan['inner'],allow_pickle=False) as z:
        x,y,ids,qx,qids=[z[k].copy() for k in ('fit_x','fit_y','fit_ids','query_x','query_ids')]
    history=[]
    for mode in ('l2','robust_stop_features','robust_implicit','robust_implicit_pc'):
        c=next(dict(c) for c in read(phase/'GRAMMAR.json')
            if c['method']=='robust_conditional' and c['origin']=='dual' and c['mechanism']==mode)
        m=Model(c);m.bind_ids(ids,qids);h=m.fit(x,y,fixed=1,selection=object())
        history.append(h);p=m.predict(qx[:9])
        if not np.isfinite(p).all() or h['stage_events'][0]['head_stationarity']>1e-9:
            raise ValueError('Actual converged head/IFT')
        if mode=='robust_stop_features':
            if h['stage_events'][0]['attention_gradient_norm']!=0:raise ValueError('Stopped feature gradient')
        elif h['stage_events'][0]['attention_gradient_norm']<=0:raise ValueError('Actual supervised feature gradient')
        before=state_hash(m.net.state_dict());pre=m.pre.digest()
        np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m)).predict(qx[:9]))
        altered=qx[:9].copy();altered[:,0]+=100;m.predict(altered)
        if state_hash(m.net.state_dict())!=before or m.pre.digest()!=pre:
            raise ValueError('Query changed frozen model or statistics')
    if len({h['curves'][0]['initialization_sha256'] for h in history})!=1:
        raise ValueError('Paired parameter allocation/init')
    for origin in ('time','direct'):
        c=next(dict(c) for c in read(phase/'GRAMMAR.json')
            if c['method']=='robust_conditional' and c['origin']==origin and c['mechanism']=='robust_implicit')
        fx=x.copy();qq=qx[:9].copy()
        if origin=='direct':fx[:,22:]=np.nan;qq[:,22:]=np.nan
        m=Model(c);m.bind_ids(ids,qids);m.fit(fx,y,fixed=1,selection=object());p=m.predict(qq)
        if origin=='time':np.testing.assert_array_equal(p[:,0],qq[:,22])
        elif not np.isfinite(p).all():raise ValueError('Direct touched NaN parent slots')
    records.append(dict(fold=fold,FIT_rows=len(x),source_sha256=sha(phase/'robust_model.py'),
        actual_four_mode_initial_tensors_equal=True,converged_heads_and_finite_feature_gradients=True,
        saved_inference_exact=True,query_model_and_statistics_invariant=True,
        direct_NaN_parent_isolation=True,Time_oldIron_exact=True,query_truth_read=False))
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,actual_three_fold_checks=records,
    actual_fits=18,engineering_not_score_evidence=True))
print(dict(passed=True,actual_fits=18))
