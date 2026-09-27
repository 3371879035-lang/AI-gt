"""Independent dual-target difference-of-max-affine root and affine-log control.

No baseline, teacher, OOF cache, query labels, or query-fitted preprocessing.
This tests a new competitive piecewise-affine parameterization, not a proved gain.
"""
from __future__ import annotations
import hashlib
import math
import time
import numpy as np
from threadpoolctl import threadpool_limits

DEFAULTS=dict(family='max_affine',target_scope='both',pieces=8,epochs=240,
              min_epochs=30,patience=35,eval_every=5,batch_size=256,
              learning_rate=.003,weight_decay=.003)

def validate_recipe(recipe):
    if not isinstance(recipe,dict) or set(recipe)-set(DEFAULTS):
        raise ValueError('Unknown max-affine recipe fields')
    p={**DEFAULTS,**recipe}
    if p['family']!='max_affine' or p['target_scope']!='both':
        raise ValueError('Independent dual-target max-affine required')
    for key in ('pieces','epochs','min_epochs','patience','eval_every','batch_size'):
        value=p[key]
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)):
            raise ValueError(key+' must be integer')
        p[key]=int(value)
        if value<(0 if key=='min_epochs' else 1):raise ValueError('Invalid '+key)
    if p['pieces'] not in (1,8) or p['min_epochs']>p['epochs']:
        raise ValueError('Only affine control and eight-piece candidate supported')
    for key in ('learning_rate','weight_decay'):
        value=p[key]
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.number)) or not np.isfinite(value):
            raise ValueError('Invalid '+key)
        p[key]=float(value)
    if not 0<p['learning_rate']<=.03 or not 0<=p['weight_decay']<=1:
        raise ValueError('Invalid optimizer settings')
    return p

def _hash_arrays(*arrays):
    h=hashlib.sha256()
    for array in arrays:
        a=np.ascontiguousarray(array)
        h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def _model(features,target_median,pieces,seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    class MaxAffine(nn.Module):
        def __init__(self):
            super().__init__();self.pieces=pieces
            self.linear=nn.Linear(features,2)
            self.a=nn.Linear(features,2*pieces);self.b=nn.Linear(features,2*pieces)
            self.register_buffer('log_median',torch.tensor(np.log(target_median),dtype=torch.float32))
            with torch.no_grad():
                self.linear.weight.zero_();self.linear.bias.zero_()
                self.a.weight.normal_(0,.02);self.a.bias.zero_()
                self.b.load_state_dict(self.a.state_dict())
        def log_forward(self,x):
            a=self.a(x).reshape(-1,2,self.pieces).max(dim=2).values
            b=self.b(x).reshape(-1,2,self.pieces).max(dim=2).values
            return self.log_median+self.linear(x)+(a-b)
        def forward(self,x):return torch.exp(torch.clamp(self.log_forward(x),-20.,20.))
    return MaxAffine()

def _stage(x,y,p,seed,*,stop=None,fixed_epochs=None):
    import torch
    center=x.mean(0);scale=x.std(0);scale=np.where(scale>1e-8,scale,1.)
    target_median=np.median(y,axis=0);loss_scale=y.mean(0)
    model=_model(x.shape[1],target_median,p['pieces'],seed)
    optimizer=torch.optim.AdamW(model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
    def features(a):return torch.tensor(np.clip((a-center)/scale,-12.,12.),dtype=torch.float32)
    tx=features(x);ty=torch.tensor(y,dtype=torch.float32);ls=torch.tensor(loss_scale,dtype=torch.float32)
    def infer(a):
        model.eval();v=features(a)
        with torch.no_grad():
            return np.concatenate([model(v[j:j+p['batch_size']]).numpy() for j in range(0,len(a),p['batch_size'])]).astype(float)
    curve=[]
    def measure(epoch):
        tr=np.mean(np.abs(infer(x)-y)/loss_scale,axis=0)
        row=dict(epoch=epoch,train_normalized_mae=float(tr.mean()),train_target_normalized_mae=tr.tolist())
        if stop is not None:
            va=np.mean(np.abs(infer(stop[0])-stop[1])/loss_scale,axis=0)
            row.update(inner_stop_normalized_mae=float(va.mean()),inner_stop_target_normalized_mae=va.tolist())
        curve.append(row);return row
    initial=measure(0);best=initial.get('inner_stop_normalized_mae',math.inf)
    best_epoch=0;last=0;actual=0;rng=np.random.default_rng(seed)
    maximum=p['epochs'] if fixed_epochs is None else int(fixed_epochs)
    for epoch in range(1,maximum+1):
        model.train();order=rng.permutation(len(x))
        for start in range(0,len(x),p['batch_size']):
            idx=order[start:start+p['batch_size']]
            loss=torch.mean(torch.abs(model(tx[idx])-ty[idx])/ls)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite max-affine loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        actual=epoch
        if epoch%p['eval_every']==0 or epoch==maximum:
            row=measure(epoch)
            if stop is not None:
                value=row['inner_stop_normalized_mae']
                if value<best-1e-10:best,best_epoch,last=value,epoch,epoch
                if epoch>=p['min_epochs'] and epoch-last>=p['patience']:break
    state=hashlib.sha256()
    state.update(_hash_arrays(center,scale,target_median,loss_scale).encode())
    for name,value in model.state_dict().items():
        state.update(name.encode());state.update(_hash_arrays(value.detach().cpu().numpy()).encode())
    meta=dict(curve=curve,actual_epochs=actual,selected_epochs=best_epoch if stop is not None else actual,
              train_rows=len(x),preprocessing_mean=center.tolist(),preprocessing_scale=scale.tolist(),
              preprocessing_clip=12.,target_median=target_median.tolist(),loss_scale=loss_scale.tolist(),
              exponent_bounds=[-20.,20.],trainable_parameters=sum(v.numel() for v in model.parameters()),
              fitted_state_sha256=state.hexdigest(),training_data_sha256=_hash_arrays(x,y),
              optimization_steps=actual*math.ceil(len(x)/p['batch_size']))
    if stop is not None:meta['best_inner_stop_normalized_mae']=best
    return infer,meta

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    started=time.perf_counter();p=validate_recipe(recipe)
    if isinstance(seed,(bool,np.bool_)) or not isinstance(seed,(int,np.integer)) or not 0<=seed<2**32:
        raise ValueError('Invalid seed')
    seed=int(seed);x,y,xe=[np.asarray(a,dtype=float) for a in (X_train,y_train,X_eval)]
    if x.ndim!=2 or xe.ndim!=2 or not x.shape[1] or xe.shape[1]!=x.shape[1] or y.shape!=(len(x),2):
        raise ValueError('Matching input matrices and two targets required')
    if len(x)<30 or len(xe)<1 or not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any() or (y>1e30).any():
        raise ValueError('Invalid data, positive finite targets and at least thirty rows required')
    if feature_names is not None:
        if len(feature_names)!=x.shape[1] or len(set(feature_names))!=len(feature_names) or set(feature_names)&{'tap_iron','tap_time_len','sample_id'}:
            raise ValueError('Invalid or forbidden feature names')
    import torch
    torch.set_num_threads(1)
    order=np.random.default_rng(seed).permutation(len(x));n_stop=math.ceil(.2*len(x))
    va,tr=order[:n_stop],order[n_stop:]
    with threadpool_limits(limits=1):
        _,inner=_stage(x[tr],y[tr],p,seed,stop=(x[va],y[va]))
        infer,meta=_stage(x,y,p,seed,fixed_epochs=inner['selected_epochs'])
        pred=infer(xe);train=infer(x)
    if not np.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('Invalid predictions')
    meta.update(recipe=p,seed=seed,inner=inner,inner_train_indices=tr.tolist(),inner_stop_indices=va.tolist(),
                train_predictions=train,feature_names=feature_names,fit_count=2,
                training_data_sha256=_hash_arrays(x,y),evaluation_rows=len(xe),
                target_scope='both',evaluation_labels_used=False,uses_champion_or_teacher=False,
                fitted_training_predictions_not_oof=True,runtime_seconds=time.perf_counter()-started,
                structure='linear(x) + max(Ax+a) - max(Bx+b), separate two-target surfaces',
                initialization='Both max banks share initial weights and cancel, giving training-target medians.')
    return pred,meta
