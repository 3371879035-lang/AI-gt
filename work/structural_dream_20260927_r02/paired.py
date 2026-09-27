"""Teacher/corrector identity experiment. No evaluation labels or data files.

Each teacher fits A, each corrector fits disjoint B. Inner stopping splits B
while A stays fixed. Full-refit shift is a separate inference-only comparator.
"""
from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.model_selection import KFold,train_test_split
from threadpoolctl import threadpool_limits

DEFAULTS=dict(family='paired_correction', mode='matched', target_scope='time',folds=3,
              width=32,epochs=200,min_epochs=30,patience=25,inner_fraction=.2,lr=.001,
              weight_decay=.01,batch_size=128,correction_scale=.05)

def validate_recipe(recipe):
    if not isinstance(recipe,dict) or set(recipe)-set(DEFAULTS):raise ValueError('Unknown paired fields')
    p=dict(DEFAULTS,**recipe)
    if p['family']!='paired_correction' or p['mode'] not in ('teacher_bag','matched','full_refit_shift') or p['target_scope'] not in ('iron','time'):
        raise ValueError('Invalid family, mode or scope')
    for k in ('folds','width','epochs','min_epochs','patience','batch_size'):
        if isinstance(p[k],bool) or not isinstance(p[k],int) or p[k]<1:raise ValueError(k)
    if not 2<=p['folds']<=5 or not 4<=p['width']<=128 or p['min_epochs']>p['epochs'] or p['epochs']>800:raise ValueError('Invalid capacity')
    for k in ('inner_fraction','lr','weight_decay','correction_scale'):
        if isinstance(p[k],bool) or not np.isfinite(p[k]):raise ValueError(k)
    if not .1<=p['inner_fraction']<=.4 or not 0<p['lr']<=.03 or not 0<=p['weight_decay']<=1 or not 0<p['correction_scale']<=1:raise ValueError('Invalid training settings')
    return p

def _teacher(x,y,xe,feature_names):
    path=Path(__file__).resolve().parents[1]/'massdream_rrsi_v2_20260926/learners.py'
    name='_paired_frozen_teacher'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return sys.modules[name]._teacher_v16(x,y,xe,feature_names)

def _hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def _corrector(x,y,t,xe,te,p,seed,*,stop=None,epochs=None):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    f=np.column_stack([x,np.log(t)])
    center=f.mean(0);scale=np.maximum(f.std(0),1e-6)
    def tensor(a,b):return torch.tensor(np.clip((np.column_stack([a,np.log(b)])-center)/scale,-12,12),dtype=torch.float32)
    tx=tensor(x,t);ty=torch.tensor(y,dtype=torch.float32);tt=torch.tensor(t,dtype=torch.float32)
    column=0 if p['target_scope']=='iron' else 1
    denom=float(y[:,column].mean())
    net=nn.Sequential(nn.Linear(f.shape[1],p['width']),nn.GELU(),nn.Linear(p['width'],p['width']),nn.GELU(),nn.Linear(p['width'],1))
    nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    def raw(a,b):
        base=b[:,column]
        return base*torch.exp((p['correction_scale']*net(a)[:,0]).clamp(-2.,2.))
    def predict(a,b):
        net.eval()
        with torch.no_grad():v=raw(tensor(a,b),torch.tensor(b,dtype=torch.float32)).numpy().astype(float)
        out=b.copy();out[:,column]=v
        return out
    def measure(epoch):
        tr=predict(x,t)
        item=dict(epoch=epoch,train_normalized_mae=float(np.abs(tr[:,column]-y[:,column]).mean()/denom))
        if stop is not None:
            sx,sy,st=stop;sp=predict(sx,st)
            item['inner_stop_normalized_mae']=float(np.abs(sp[:,column]-sy[:,column]).mean()/denom)
        return item
    curve=[measure(0)];best_epoch=0;best=curve[0].get('inner_stop_normalized_mae',float('inf'));last=0
    rng=np.random.default_rng(seed);maximum=p['epochs'] if epochs is None else epochs
    for e in range(1,maximum+1):
        net.train();order=rng.permutation(len(x))
        for k in range(0,len(x),p['batch_size']):
            ids=order[k:k+p['batch_size']]
            loss=torch.abs(raw(tx[ids],tt[ids])-ty[ids,column]).mean()/denom
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite correction loss')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        row=measure(e);curve.append(row)
        if stop is not None:
            value=row['inner_stop_normalized_mae']
            if value<best-1e-7:best,best_epoch,last=value,e,e
            if e>=p['min_epochs'] and e-last>=p['patience']:break
    state=hashlib.sha256()
    for k,v in net.state_dict().items():state.update(k.encode());state.update(v.detach().numpy().tobytes())
    meta=dict(curve=curve,selected_epochs=best_epoch if stop is not None else maximum,
              actual_epochs=len(curve)-1,preprocessing_mean=center.tolist(),preprocessing_scale=scale.tolist(),
              fitted_state_sha256=state.hexdigest(),parameters=sum(v.numel() for v in net.parameters()))
    return predict(xe,te),meta

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    import torch
    start=time.perf_counter();p=validate_recipe(recipe)
    x,y,xe=[np.asarray(a,dtype=float) for a in (X_train,y_train,X_eval)]
    if x.ndim!=2 or xe.ndim!=2 or xe.shape[1]!=x.shape[1] or y.shape!=(len(x),2) or len(x)<45 or len(xe)<1:raise ValueError('Invalid shapes')
    if any(not np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any():raise ValueError('Invalid values')
    if isinstance(seed,bool) or not isinstance(seed,int) or seed<0:raise ValueError('Invalid seed')
    torch.set_num_threads(1)
    query=np.concatenate([x,xe]);members=[];teachers=[];traces=[];curves=[]
    oof_teacher=np.full_like(y,np.nan)
    with threadpool_limits(limits=1):
        full_teacher=_teacher(x,y,query,feature_names) if p['mode']=='full_refit_shift' else None
        for k,(a,b) in enumerate(KFold(p['folds'],shuffle=True,random_state=seed).split(x)):
            # One fit predicts the corrector data AND deployment data. No teacher
            # refit occurs between those predictions in matched mode.
            tp=_teacher(x[a],y[a],np.concatenate([x[b],query]),feature_names)
            tb,tq=tp[:len(b)],tp[len(b):];oof_teacher[b]=tb;teachers.append(tq)
            trace=dict(pair=k,teacher_train_indices=a.tolist(),corrector_train_indices=b.tolist(),
                teacher_training_hash=_hash(np.column_stack([x[a],y[a]])),
                teacher_used_for_deployment='same_fit' if full_teacher is None else 'separately_fitted_all_outer_training_rows')
            if p['mode']=='teacher_bag':
                out=tq;trace.update(selected_epochs=None,corrector_fitted=False)
            else:
                it,iv=train_test_split(np.arange(len(b)),test_size=p['inner_fraction'],random_state=seed+k)
                _,inner=_corrector(x[b[it]],y[b[it]],tb[it],x[b[iv]],tb[iv],p,seed+k,stop=(x[b[iv]],y[b[iv]],tb[iv]))
                eval_teacher=tq if full_teacher is None else full_teacher
                out,final=_corrector(x[b],y[b],tb,query,eval_teacher,p,seed+k,epochs=inner['selected_epochs'])
                trace.update(inner_train_indices=b[it].tolist(),inner_stop_indices=b[iv].tolist(),selected_epochs=inner['selected_epochs'],corrector_fitted=True)
                curves.append(dict(pair=k,inner=inner,final=final))
            traces.append(trace);members.append(out)
    combined=np.mean(members,axis=0);teacher_avg=np.mean(teachers,axis=0)
    if not np.isfinite(combined).all() or (combined<=0).any():raise FloatingPointError('Invalid corrected prediction')
    meta=dict(recipe=p,seed=seed,pair_traces=traces,pair_curves=curves,
        train_predictions=combined[:len(x)],teacher_eval_predictions=teacher_avg[len(x):],
        oof_teacher_predictions=oof_teacher,
        actual_epochs=sum(t.get('selected_epochs') or 0 for t in traces),
        teacher_fits=p['folds']+int(p['mode']=='full_refit_shift'),
        evaluation_labels_used=False,preprocessing='each corrector training subset only',
        training_diagnostic='Ensemble fitted predictions; not independent OOF performance',
        aggregation='Mean of complete teacher-corrector pairs in raw target space',
        runtime_seconds=time.perf_counter()-start,model_weights_saved=False)
    return combined[len(x):],meta
