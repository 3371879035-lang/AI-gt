"""Actual three-fold engineering gate; query labels are not loaded or used."""
import sys,time
import numpy as np
import torch
from common import ROOT,read,write,sha
phase=ROOT/'whole_support_origin_v35';sys.path.insert(0,str(phase))
from whole_model import Model,adapt
manifest=read(phase/'DATA_MANIFEST.json');grammar=read(phase/'GRAMMAR.json');rows=[]
for fold,plan in manifest['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Actual FIT file changed')
    with np.load(plan['inner'],allow_pickle=False) as z:
        # No selection_y, parent_prediction, or metrics-only truth accessed.
        x=z['fit_x'].copy();y=z['fit_y'].copy();ids=z['fit_ids'].copy()
        qx=z['query_x'].copy();qid=z['query_ids'].copy()
    if set(ids)&set(qid):raise ValueError('Actual role overlap')
    initials={};start=time.monotonic()
    for origin,mode in [('time','fit_risk'),('time','deleted_risk'),('time','deleted_risk_pc'),
                        ('dual','deleted_risk'),('direct','deleted_risk')]:
        c=next(dict(c) for c in grammar if c['method']=='whole_support' and c['origin']==origin and c['mechanism']==mode)
        m=Model(c);m.bind_ids(ids,qid);h=m.fit(x,y,selection=(object(),object()),fixed=1)
        p=m.predict(qx[:9])
        if origin=='time' and not np.array_equal(p[:,0],qx[:9,22]):raise ValueError('Old Iron changed')
        if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Prediction')
        if origin=='direct':
            sentinel=qx[:9].copy();sentinel[:,22:]=np.nan
            if not np.array_equal(p,m.predict(sentinel)):raise ValueError('Direct read parent')
        else:
            oldstep=m.steps;m.steps=0
            if not np.array_equal(m.predict(qx[:9]),qx[:9,22:24]):raise ValueError('Zero residual not exact')
            m.steps=oldstep
        if h['stage_events'][0]['attention_gradient_norm']<=0:raise ValueError('Inactive representation gradient')
        initials[origin+'_'+mode]=h['curves'][0]['parameter_sha256']
        # Full actual support basis: compare explicit removal of five target rows,
        # conditional on the learned representation, fixed n*lambda penalty.
        with torch.no_grad():
            phi=m.basis(x).double()
            target=torch.tensor((y[:,1:2]-x[:,23:24])/m.unit[1] if origin=='time' else
                       (y-x[:,22:24])/m.unit if origin=='dual' else y/m.unit,dtype=torch.float64)
            w,fitp,deleted,lev=adapt(phi,target,c['ridge'])
            for i in (0,1,len(x)//2,len(x)-2,len(x)-1):
                take=torch.arange(len(x))!=i;s,t=phi[take],target[take]
                wi=torch.linalg.solve(s.T@s+len(x)*c['ridge']*torch.eye(phi.shape[1],dtype=torch.float64),s.T@t)
                torch.testing.assert_close(phi[i]@wi,deleted[i],atol=1e-9,rtol=1e-9)
        rows.append(dict(fold=fold,origin=origin,mechanism=mode,FIT_rows=len(x),
            actual_delete_one_checks=5,finite_leverage_max=float(lev.max()),
            attention_gradient_norm=h['stage_events'][0]['attention_gradient_norm'],
            source_sha256=sha(phase/'whole_model.py'),data_sha256=plan['inner_sha256'],
            query_labels_accessed=False,explicit_deletion_exact=True,seconds=time.monotonic()-start))
    if len(set(initials[k] for k in initials if k.startswith('time_')))!=1:
        raise ValueError('Paired ordinary/deleted/PC initialization mismatch')
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,checks=rows,
    actual_fold_paired_risks=3,official_inner_truth_read=False,actual_FIT_function_updated=True,
    end_to_end_independent_validation_claimed=False,engineering_only=True))
print(dict(passed=True,actual_short_fits=len(rows),explicit_actual_deletions=5*len(rows),rows_not_published=True))
