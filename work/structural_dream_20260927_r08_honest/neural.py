"""Honest main/residual expert pairs: no transfer to a different fitted main."""
from __future__ import annotations
import hashlib
import importlib.util
import math
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits

SOURCE=Path(__file__).resolve().parent.parent/'structural_dream_20260927_r07_crossfit/neural.py'
spec=importlib.util.spec_from_file_location('_r08_crossfit_components',SOURCE)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)


def validate_recipe(recipe):
    q=dict(recipe)
    mode=q.pop('expert_mode',None)
    if mode not in ('main_only','paired_attention'):
        raise ValueError('Explicit honest expert mode required')
    p=base.validate_recipe(q)
    if p['mechanism']!='frozen_sparse_residual' or p['residual_arch']!='attention' or p['anchor_mode']!='crossfit':
        raise ValueError('Fix residual architecture and feature representation for this comparison')
    p['expert_mode']=mode
    return p


def _predict(model, infer_main, x, center, scale, gain, batch_size):
    import torch
    model.eval()
    a=torch.tensor((x-center)/scale,dtype=torch.float32)
    corrections=[]
    with torch.no_grad():
        for start in range(0,len(a),batch_size):
            corrections.append((gain*model(a[start:start+batch_size])).clamp(-5,5).numpy())
    delta=np.concatenate(corrections)
    main=infer_main(x)
    return (main*np.exp(delta)).astype(float),delta


def _residual_fit(x,y,xe,p,seed,infer_main,center,scale,*,stop_y=None,epochs=None):
    import torch
    model=base._attention(x.shape[1],p,seed)
    tx=torch.tensor((x-center)/scale,dtype=torch.float32)
    anchor=torch.tensor(infer_main(x),dtype=torch.float32)
    ty=torch.tensor(y[:,[1]],dtype=torch.float32)
    normalizer=float(y[:,1].mean())
    gain=p['attention_scale']*max(float(np.log(y[:,1]).std()),1e-6)
    bs=p['main_recipe']['batch_size']
    optimizer=torch.optim.AdamW(model.parameters(),lr=p['residual_lr'],weight_decay=p['residual_weight_decay'])
    best,selected,stale=float('inf'),0,0
    curve=[]
    if stop_y is not None:
        pred,_=_predict(model,infer_main,xe,center,scale,gain,bs)
        best=float(np.abs(pred[:,0]-stop_y[:,1]).mean()/normalizer)
        curve=[dict(epoch=0,inner_stop_normalized_mae=best)]
    rng=np.random.default_rng(seed)
    limit=p['residual_max_epochs'] if epochs is None else int(epochs)
    executed=0
    for epoch in range(1,limit+1):
        executed=epoch;model.train();order=rng.permutation(len(x));total=0.
        for start in range(0,len(order),bs):
            ids=order[start:start+bs]
            pred=anchor[ids]*torch.exp((gain*model(tx[ids])).clamp(-5,5))
            loss=torch.abs(pred-ty[ids]).mean()/normalizer
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite residual loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step();total+=float(loss.detach())*len(ids)
        if stop_y is not None:
            pred,_=_predict(model,infer_main,xe,center,scale,gain,bs)
            score=float(np.abs(pred[:,0]-stop_y[:,1]).mean()/normalizer)
            curve.append(dict(epoch=epoch,inner_fit_normalized_mae=total/len(x),inner_stop_normalized_mae=score))
            if score<best-p['residual_early_stop_min_delta']:
                best,selected,stale=score,epoch,0
            else:stale+=1
            if epoch>=p['residual_min_epochs'] and stale>=p['residual_patience']:break
    return model,dict(selected_epochs=selected if stop_y is not None else limit,
        executed_epochs=executed,curve=curve,gain=gain,normalizer=normalizer,
        state_sha256=base._state_hash(model),parameters=sum(v.numel() for v in model.parameters()))


def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    import torch
    start=time.perf_counter();p=validate_recipe(recipe)
    x,y,xe=map(lambda a:np.asarray(a,float),(X_train,y_train,X_eval))
    if (x.ndim!=2 or xe.ndim!=2 or xe.shape[1]!=x.shape[1] or y.shape!=(len(x),2)
        or len(x)<120 or len(xe)<1 or not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any()):
        raise ValueError('Finite matrices, >=120 training rows and positive targets required')
    if not isinstance(seed,int) or isinstance(seed,bool) or seed<0:raise ValueError('Invalid seed')
    if not feature_names or len(feature_names)!=x.shape[1] or len(set(feature_names))!=len(feature_names):
        raise ValueError('Unique feature names required')
    names=p['main_recipe']['input_features'];ids=[feature_names.index(n) for n in names]
    x,xe=x[:,ids],xe[:,ids]
    torch.set_num_threads(1)
    blocks=np.array_split(np.random.default_rng(seed+700001).permutation(len(x)),p['crossfit_folds'])
    predictions=[];train_predictions=[];main_predictions=[];main_training=[];experts=[]
    with threadpool_limits(limits=1):
        for k,held in enumerate(blocks):
            fit=np.setdiff1d(np.arange(len(x)),held)
            model,infer,center,scale,main_meta=base._fit_main(x[fit],y[fit],p,seed,fit)
            before=base._state_hash(model)
            main_eval=infer(xe).astype(float);main_train=infer(x).astype(float)
            if p['expert_mode']=='main_only':
                pv,pt=main_eval,main_train
                meta=dict(selected_epochs=0,curve=[],gain=0.,parameters=0)
                inner=dict(curve=[]);rtrain,rstop=np.array([],int),np.array([],int)
                correction_max=0.
            else:
                rtr,rva=base._split(len(held),seed+200003+k,p['main_recipe']['inner_fraction'])
                rtrain,rstop=held[rtr],held[rva]
                residual_seed=seed+1009*k
                _,inner=_residual_fit(x[rtrain],y[rtrain],x[rstop],p,residual_seed,infer,center,scale,stop_y=y[rstop])
                residual,meta=_residual_fit(x[held],y[held],xe,p,residual_seed,infer,center,scale,epochs=inner['selected_epochs'])
                pv,delta=_predict(residual,infer,xe,center,scale,meta['gain'],p['main_recipe']['batch_size'])
                pt,_=_predict(residual,infer,x,center,scale,meta['gain'],p['main_recipe']['batch_size'])
                correction_max=float(np.abs(delta).max())
            after=base._state_hash(model)
            if before!=after:raise RuntimeError('Paired main changed during residual learning')
            predictions.append(pv);train_predictions.append(pt)
            main_predictions.append(main_eval);main_training.append(main_train)
            experts.append(dict(fold=k,main_fit_indices=fit.tolist(),residual_indices=held.tolist(),
                residual_inner_fit_indices=rtrain.tolist(),residual_inner_stop_indices=rstop.tolist(),
                main_selection_train_indices=main_meta['main_selection_train_indices'],
                main_selection_stop_indices=main_meta['main_selection_stop_indices'],
                main_state_before=before,main_state_after=after,main_selected_epochs=main_meta['selected_epochs'],
                residual=meta,inner=inner,max_abs_eval_log_correction=correction_max,
                main_held_time_wmape=float(np.abs(infer(x[held])[:,0]-y[held,1]).sum()/y[held,1].sum())))
    pred=np.tile(np.median(y,0),(len(xe),1));fitted=np.tile(np.median(y,0),(len(x),1))
    main_pred,main_train=pred.copy(),fitted.copy()
    pred[:,1]=np.mean(predictions,axis=0)[:,0];fitted[:,1]=np.mean(train_predictions,axis=0)[:,0]
    main_pred[:,1]=np.mean(main_predictions,axis=0)[:,0];main_train[:,1]=np.mean(main_training,axis=0)[:,0]
    if not np.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('Invalid prediction')
    return pred,dict(recipe=p,seed=seed,experts=experts,train_predictions=fitted,
        main_eval_predictions=main_pred,main_train_predictions=main_train,
        main_frozen=True,evaluation_labels_used=False,evaluation_features_used_for_fitting=False,
        correction_mae=float(np.abs(pred[:,1]-main_pred[:,1]).mean()),
        source_component_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        fit_count=6+(6 if p['expert_mode']=='paired_attention' else 0),
        runtime_seconds=time.perf_counter()-start,
        caveat='Three 2/3-data mains; residual holds other 1/3. Training metric of the ensemble is in-sample, not OOF validation. Fixed equal expert average.')
