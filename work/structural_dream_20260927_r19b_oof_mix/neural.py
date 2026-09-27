"""Iron complement calibration; all weight fitting uses inner OOF rows only."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;WORK=HERE.parent
TARGETS=['tap_iron','tap_time_len']

def validate_recipe(recipe):
    if set(recipe)-{'family','mode','target_scope'}:raise ValueError('Unknown field')
    p=dict(family='oof_soft_tree_iron',mode='oof_mix',target_scope='iron',**{})
    p.update(recipe)
    if p['family']!='oof_soft_tree_iron' or p['mode'] not in ('baseline','oof_mix') or p['target_scope']!='iron':
        raise ValueError('Invalid frozen OOF experiment')
    return p

def weight(y,base,candidate):
    y,base,candidate=[np.asarray(a,float) for a in (y,base,candidate)]
    if y.shape!=base.shape or y.shape!=candidate.shape or not all(np.isfinite(a).all() for a in (y,base,candidate)):
        raise ValueError('Weight data differ')
    delta=candidate-base;keep=np.abs(delta)>1e-12
    if not keep.any():return 0.
    knots=(y[keep]-base[keep])/delta[keep];weights=np.abs(delta[keep]);order=np.argsort(knots)
    index=np.searchsorted(np.cumsum(weights[order]),weights.sum()/2,side='left')
    return float(np.clip(knots[order[index]],0,1))

def baseline_frame(x,names,y=None):
    import pandas as pd
    frame=pd.DataFrame(x,columns=names)
    # Schema-only local identifiers. Legacy fit_v17 drops this column before fitting;
    # all downstream predictors select named numeric features. No ID feature is used.
    frame.insert(0,'sample_id',[f'adapter_row_{i}' for i in range(len(x))])
    if y is not None:
        for j,name in enumerate(TARGETS):frame[name]=y[:,j]
    return frame

def fit_baseline(x,y,names):
    sys.path.insert(0,str(WORK/'v20y_final_20260926'))
    from v20y_model import V20Y
    frame=baseline_frame(x,names,y)
    model=V20Y().fit(frame)
    return lambda xe:model.predict(baseline_frame(xe,names))

def fit_tree(x,y,xe,seed,names):
    spec=importlib.util.spec_from_file_location('_r19_tree',WORK/'structural_dream_20260927_r17_roots/neural.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.fit_predict(dict(family='soft_tree',shared=False),x,y,xe,seed=seed,feature_names=names)

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    import hashlib
    import json
    p=validate_recipe(recipe);x,y,xe=[np.asarray(a,float) for a in (X_train,y_train,X_eval)]
    if x.ndim!=2 or xe.ndim!=2 or y.shape!=(len(x),2) or x.shape[1]!=xe.shape[1] or len(x)<45:
        raise ValueError('Invalid train/eval arrays')
    if not feature_names or len(feature_names)!=x.shape[1] or not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any():
        raise ValueError('Feature names/finite data/positive labels required')
    parts=[];root_meta=[];baseline_count=0;tree_count=0
    with threadpool_limits(limits=1):
        alpha=0.;oof_base=np.empty_like(y);oof_tree=np.empty_like(y)
        if p['mode']=='oof_mix':
            for tr,va in KFold(3,shuffle=True,random_state=seed).split(x):
                infer=fit_baseline(x[tr],y[tr],feature_names);baseline_count+=1
                oof_base[va]=infer(x[va]);pred=[]
                for s in (seed,seed+1):
                    a,m=fit_tree(x[tr],y[tr],x[va],s,feature_names);pred.append(a);tree_count+=1
                    root_meta.append(dict(seed=s,fitted_state_sha256=m['fitted_state_sha256']))
                oof_tree[va]=np.mean(pred,0)
                parts.append(dict(train=tr.tolist(),valid=va.tolist()))
            alpha=weight(y[:,0],oof_base[:,0],oof_tree[:,0])
        infer=fit_baseline(x,y,feature_names);baseline_count+=1
        base=infer(xe);base_train=infer(x);pred=base.copy();train=base_train.copy()
        final=[]
        if p['mode']=='oof_mix':
            ep=[];tp=[]
            for s in (seed,seed+1):
                a,m=fit_tree(x,y,xe,s,feature_names);tree_count+=1;ep.append(a);tp.append(m['train_predictions'])
                final.append(dict(seed=s,fitted_state_sha256=m['fitted_state_sha256'],selected_epochs=m['selected_epochs']))
            e=np.mean(ep,0);t=np.mean(tp,0)
            pred[:,0]=(1-alpha)*base[:,0]+alpha*e[:,0]
            train[:,0]=(1-alpha)*base_train[:,0]+alpha*t[:,0]
    h=hashlib.sha256()
    for a in (x,y,base_train):h.update(np.ascontiguousarray(a).tobytes())
    h.update(json.dumps(dict(alpha=alpha,root=final,recipe=p),sort_keys=True).encode())
    meta=dict(recipe=p,alpha=alpha,oof_parts=parts,inner_tree_states=root_meta,final_tree_states=final,
        baseline_pipeline_fits=baseline_count,tree_pipeline_fits=tree_count,
        train_predictions=train,baseline_predictions=base,baseline_train_predictions=base_train,
        fitted_state_sha256=h.hexdigest(),fingerprint_scope='Fit-evidence digest, not serialized baseline model weights',
        coefficient_source='Three-fold training OOF exact convex MAE minimizer on Iron only',
        evaluation_labels_used=False,training_predictions_are_in_sample=True,seed=seed,target_scope='iron')
    if p['mode']=='oof_mix':
        meta.update(oof_baseline=oof_base,oof_candidate=oof_tree,candidate_predictions=e,
                    candidate_train_predictions=t,oof_alpha_loss=float(np.abs(y[:,0]-((1-alpha)*oof_base[:,0]+alpha*oof_tree[:,0])).mean()),
                    oof_baseline_loss=float(np.abs(y[:,0]-oof_base[:,0]).mean()))
    return pred,meta
