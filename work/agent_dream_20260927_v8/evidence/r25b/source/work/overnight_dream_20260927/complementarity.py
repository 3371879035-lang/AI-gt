"""Training-only crossfit calibration between actual MDV2 and a neural expert.

No stored out-of-fold predictions, evaluation labels, or dataset files are read.
"""
from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
BASE_RECIPE=dict(family='residual_mlp',target='raw',representation='standard',depth=2,
                 width=128,epochs=360,ridge=10.,mix=.25,target_scope='time',teacher_kind='v16_components')
DEFAULTS=dict(family='crossfit_complementarity',calibration_mode='global',folds=3,target_scope='time',
              baseline_seed=260926,neural_recipe=None,expert_seed_offsets=[0])

def _load(name,path):
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return sys.modules[name]

def validate_recipe(recipe):
    if not isinstance(recipe,dict): raise ValueError('Recipe must be an object')
    unknown=set(recipe)-set(DEFAULTS)
    if unknown: raise ValueError('Unsupported complementarity fields: '+','.join(sorted(unknown)))
    p=dict(DEFAULTS,**recipe)
    if p['family']!='crossfit_complementarity' or p['target_scope']!='time': raise ValueError('Only Time crossfit_complementarity is supported')
    if p['calibration_mode'] not in ('global','disagreement_bins','fixed_half'): raise ValueError('Unknown calibration mode')
    for k in ('folds','baseline_seed'):
        if isinstance(p[k],bool) or not isinstance(p[k],(int,np.integer)): raise ValueError(k+' must be integer')
        p[k]=int(p[k])
    if p['folds'] not in (3,5): raise ValueError('Crossfit folds must be three or five')
    if not 0<=p['baseline_seed']<2**31: raise ValueError('Invalid baseline seed')
    offsets=p['expert_seed_offsets']
    if not isinstance(offsets,list) or len(offsets) not in (1,3): raise ValueError('expert_seed_offsets requires a list of one or three offsets')
    if any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or not 0<=v<=10000 for v in offsets): raise ValueError('Expert seed offsets must be nonnegative integers <=10000')
    p['expert_seed_offsets']=[int(v) for v in offsets]
    if len(set(p['expert_seed_offsets']))!=len(offsets):raise ValueError('Duplicate expert seed offsets')
    if not isinstance(p['neural_recipe'],dict): raise ValueError('nested neural_recipe is required')
    neural=_load('_night_complementarity_neural',HERE/'neural.py')
    p['neural_recipe']=neural.validate_recipe(p['neural_recipe'])
    if p['neural_recipe']['target_scope']!='time': raise ValueError('Nested neural recipe must target Time')
    if p['neural_recipe']['teacher_kind']!='none': raise ValueError('This calibration experiment requires an independent neural expert')
    return p

def optimal_alpha(y,base,expert):
    """Exact convex MAE optimizer: |d| weighted median of (y-base)/d."""
    y,base,expert=[np.asarray(a,float) for a in (y,base,expert)]
    if y.ndim!=1 or y.shape!=base.shape or y.shape!=expert.shape or not len(y): raise ValueError('Matching nonempty vectors required')
    if not all(np.isfinite(a).all() for a in (y,base,expert)): raise ValueError('Nonfinite calibration vectors')
    d=expert-base;mask=np.abs(d)>1e-12
    if not mask.any(): return 0.
    z=(y[mask]-base[mask])/d[mask];w=np.abs(d[mask]);order=np.argsort(z,kind='stable')
    index=np.searchsorted(np.cumsum(w[order]),w.sum()*.5,side='left')
    return float(np.clip(z[order[index]],0.,1.))

def fit_calibration(y,base,expert,mode):
    base=np.asarray(base,float);expert=np.asarray(expert,float)
    if (base<=0).any(): raise ValueError('Baseline must be positive')
    global_alpha=optimal_alpha(y,base,expert)
    if mode=='global': return dict(mode=mode,alphas=[global_alpha],boundary=None,counts=[len(base)])
    if mode!='disagreement_bins': raise ValueError('Calibration fitting requires a trainable mode')
    disagreement=np.abs(expert-base)/base
    boundary=float(np.median(disagreement));bins=disagreement>boundary
    alphas=[];counts=[]
    for flag in (False,True):
        mask=bins==flag;counts.append(int(mask.sum()))
        alphas.append(optimal_alpha(np.asarray(y)[mask],base[mask],expert[mask]) if mask.any() else global_alpha)
    return dict(mode=mode,alphas=alphas,boundary=boundary,counts=counts,empty_bin_fallback=global_alpha)

def apply_calibration(base,expert,calibration):
    base=np.asarray(base,float);expert=np.asarray(expert,float)
    if base.shape!=expert.shape or not np.isfinite(base).all() or (base<=0).any() or not np.isfinite(expert).all(): raise ValueError('Invalid base/expert vectors')
    if calibration['mode']=='disagreement_bins':
        bins=(np.abs(expert-base)/base>calibration['boundary']).astype(int)
        alpha=np.asarray(calibration['alphas'])[bins]
    else: alpha=np.full(base.shape,calibration['alphas'][0])
    return base+alpha*(expert-base),alpha

def _fit_baseline(x,y,xe,seed,feature_names):
    """Cold retrain the complete historical algorithm, never a stored teacher."""
    import pandas as pd
    frozen=HERE.parent/'v20y_final_20260926'
    if str(frozen) not in sys.path:sys.path.insert(0,str(frozen))
    import core
    if Path(core.__file__).resolve()!=frozen/'core.py': raise RuntimeError('Wrong frozen core origin')
    if list(feature_names or [])!=list(core.ALL_FEATURES): raise ValueError('Exact historical feature names/order required')
    from v20y_model import V20Y
    if Path(sys.modules['v20y_model'].__file__).resolve()!=frozen/'v20y_model.py': raise RuntimeError('Wrong V20Y origin')
    legacy=_load('_night_complementarity_legacy',HERE.parent/'massdream_rrsi_v2_20260926/learners.py')
    train=pd.DataFrame(x,columns=feature_names)
    # Only an index for the frozen code's drop operation; never a model input.
    train['sample_id']=np.arange(len(train)).astype(str)
    train[['tap_iron','tap_time_len']]=y
    evaluation=pd.DataFrame(xe,columns=feature_names)
    model=V20Y().fit(train)
    base=np.asarray(model.predict(evaluation),float)
    residual,meta=legacy.fit_predict(BASE_RECIPE,x,y,xe,seed=seed,feature_names=feature_names)
    base[:,1]=.75*base[:,1]+.25*residual[:,1]
    return base,dict(version='MDV2_TimeResidual_322',recipe=dict(BASE_RECIPE),seed=int(seed),
                     fit_kind='complete_V20Y_plus_historical_OOF_teacher_residual_MLP_cold_refit',legacy=meta)

def _fit_neural(recipe,x,y,xe,seed,feature_names):
    return _load('_night_complementarity_neural',HERE/'neural.py').fit_predict(recipe,x,y,xe,seed=seed,feature_names=feature_names)

def _json_meta(meta):
    # Large diagnostic arrays are not nested into JSON; arrays returned separately below.
    if isinstance(meta,dict):return {k:_json_meta(v) for k,v in meta.items() if not isinstance(v,np.ndarray)}
    if isinstance(meta,(list,tuple)):return [_json_meta(v) for v in meta]
    if isinstance(meta,np.generic):return meta.item()
    if isinstance(meta,np.ndarray):return meta.tolist()
    return meta

def _disagreement_summary(base,expert):
    d=expert[:,1]-base[:,1]
    return dict(rms_minutes=float(np.sqrt(np.mean(d*d))),mean_abs_relative=float(np.mean(np.abs(d)/base[:,1])),
                relative_quantiles=np.quantile(np.abs(d)/base[:,1],[.1,.5,.9]).tolist())

def _seed_disagreement(members):
    """RMS across members and rows about their mean; pairwise RMS is separate."""
    a=np.asarray(members,float)
    mean=a.mean(axis=0)
    centered=a-mean[None]
    pairwise=[float(np.sqrt(np.mean((a[i,:,1]-a[j,:,1])**2))) for i in range(len(a)) for j in range(i)]
    return dict(members=len(a),rows=a.shape[1],rms_time_about_ensemble_minutes=float(np.sqrt(np.mean(centered[:,:,1]**2))),
                rms_iron_about_ensemble=float(np.sqrt(np.mean(centered[:,:,0]**2))),
                pairwise_time_rms_minutes=pairwise,
                mean_pairwise_time_rms_minutes=float(np.mean(pairwise)) if pairwise else 0.)

def _fit_expert(recipe,x,y,xe,seed,feature_names,offsets):
    predictions=[];members=[]
    for offset in offsets:
        actual_seed=int(seed)+offset
        pred,meta=_fit_neural(recipe,x,y,xe,actual_seed,feature_names)
        pred=np.asarray(pred,float)
        if pred.shape!=(len(xe),2) or not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Invalid expert member predictions')
        predictions.append(pred);members.append(dict(actual_seed=actual_seed,offset=offset,learner=_json_meta(meta)))
    stack=np.stack(predictions)
    # Single-member returns preserve the prior prediction path exactly.
    out=predictions[0] if len(predictions)==1 else stack.mean(axis=0)
    summary=dict(members[0]['learner'])
    summary.update(expert_members=members,expert_actual_seeds=[v['actual_seed'] for v in members],
                   expert_aggregation='single_member' if len(members)==1 else 'arithmetic_mean_raw_predictions',
                   seed_disagreement=_seed_disagreement(stack),
                   actual_epochs_scope='first expert member only; all member epochs and inner curves are retained in expert_members')
    return out,summary,stack

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    p=validate_recipe(recipe);start=time.perf_counter()
    if isinstance(seed,bool) or not isinstance(seed,(int,np.integer)) or not 0<=int(seed)+max(p['expert_seed_offsets'])<2**31 or seed<0:raise ValueError('Invalid effective expert seed')
    x,y,xe=[np.asarray(a,float) for a in (X_train,y_train,X_eval)]
    if x.ndim!=2 or xe.ndim!=2 or x.shape[1]!=xe.shape[1] or y.shape!=(len(x),2) or len(x)<45 or not len(xe):raise ValueError('Invalid training/evaluation shapes; require >=45 training rows for nested neural fits')
    if not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any():raise ValueError('Finite inputs and positive targets required')
    if feature_names is None or len(feature_names)!=x.shape[1]:raise ValueError('Feature names required')
    trace=[];oofbase=oofexpert=None
    with threadpool_limits(limits=1):
        if p['calibration_mode']!='fixed_half':
            oofbase=np.full_like(y,np.nan);oofexpert=np.full_like(y,np.nan);coverage=np.zeros(len(y),int)
            for i,(tr,va) in enumerate(KFold(p['folds'],shuffle=True,random_state=seed).split(x)):
                bp,bm=_fit_baseline(x[tr],y[tr],x[va],p['baseline_seed'],feature_names)
                ep,em,_=_fit_expert(p['neural_recipe'],x[tr],y[tr],x[va],seed,feature_names,p['expert_seed_offsets'])
                oofbase[va]=bp;oofexpert[va]=ep;coverage[va]+=1
                trace.append(dict(fold=i,train_indices=tr.tolist(),valid_indices=va.tolist(),overlap=0,
                                  baseline=_json_meta(bm),neural=_json_meta(em)))
            if not np.all(coverage==1) or not np.isfinite(oofbase).all() or not np.isfinite(oofexpert).all():raise RuntimeError('Incomplete crossfit predictions')
            cal=fit_calibration(y[:,1],oofbase[:,1],oofexpert[:,1],p['calibration_mode'])
        else: cal=dict(mode='fixed_half',alphas=[.5],boundary=None,counts=[],oof_calibration_skipped=True)
        # Evaluate train and eval in one fit; train diagnostics are explicitly fitted, not held out.
        combined=np.concatenate([x,xe]);bp,bm=_fit_baseline(x,y,combined,p['baseline_seed'],feature_names)
        ep,em,full_members=_fit_expert(p['neural_recipe'],x,y,combined,seed,feature_names,p['expert_seed_offsets'])
    combined_pred=bp.copy();combined_pred[:,1],alpha=apply_calibration(bp[:,1],ep[:,1],cal)
    train_pred,pred=combined_pred[:len(x)],combined_pred[len(x):]
    if not np.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('Nonpositive/nonfinite prediction')
    sources=[HERE/'complementarity.py',HERE/'neural.py',HERE.parent/'massdream_rrsi_v2_20260926/learners.py']
    sources+=list((HERE.parent/'v20y_final_20260926').glob('*.py'))
    meta=dict(family=p['family'],recipe=p,seed=int(seed),calibration=cal,calibration_trace=trace,
        evaluation_labels_used=False,calibration_outer_labels_used=False,fit_pairs=len(trace)+1,
        baseline_cold_refits=len(trace)+1,neural_cold_refits=(len(trace)+1)*len(p['expert_seed_offsets']),
        expert_ensemble_fits=len(trace)+1,expert_actual_seeds=[int(seed)+v for v in p['expert_seed_offsets']],
        baseline_source='historical r02_1_6520a7e7ad0e recipe; Time=.75*complete V20Y+.25*old residual_mlp; fixed baseline seed',
        train_predictions_kind=('full_training_fitted_predictions_with_prespecified_fixed_half' if oofbase is None else 'full_training_fitted_predictions_with_training_crossfit_calibration') + '; NOT out-of-fold generalization',
        train_prediction_teacher=('full_training_fitted_predictions_with_prespecified_fixed_half' if oofbase is None else 'full_training_fitted_predictions_with_training_crossfit_calibration') + '; NOT out-of-fold generalization',
        calibration_oof_predictions_kind='not generated: prespecified fixed half' if oofbase is None else 'base/expert OOF; calibration itself fitted on these labels, so calibrated OOF is not independent',
        actual_epochs=em.get('actual_epochs'),inner=_json_meta(em.get('inner')),
        inner_curve_scope='ONLY FIRST MEMBER of final full-training neural expert; all actual seeds/member inner curves are in full_neural.expert_members; crossfit member curves are in calibration_trace',
        full_baseline=_json_meta(bm),full_neural=_json_meta(em),
        seed_disagreement_full_train=_seed_disagreement(full_members[:,:len(x)]),
        seed_disagreement_eval=_seed_disagreement(full_members[:,len(x):]),
        disagreement_full_train=_disagreement_summary(bp[:len(x)],ep[:len(x)]),
        disagreement_eval=_disagreement_summary(bp[len(x):],ep[len(x):]),
        disagreement_oof=None if oofbase is None else _disagreement_summary(oofbase,oofexpert),
        eval_alpha_mean=float(alpha[len(x):].mean()),eval_alpha_quantiles=np.quantile(alpha[len(x):],[0,.5,1]).tolist(),
        source_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in sources},seconds=time.perf_counter()-start,
        train_predictions=train_pred,teacher_eval_predictions=bp[len(x):],
        full_baseline_train=bp[:len(x)],full_expert_train=ep[:len(x)],
        expert_eval=ep[len(x):])
    if oofbase is not None:
        meta['oof_baseline']=oofbase;meta['oof_expert']=oofexpert
    return pred,meta
