"""Cross-sample residual memory with disjoint teacher/bank/query roles.

Distance-only and learned Attention share labels, retrieval and zero gates.
The role teachers are smaller than the deployed main: this scale mismatch is
explicitly recorded and must be diagnosed, not hidden by outer-fold tuning.
"""
import hashlib
import importlib.util
from pathlib import Path
import numpy as np

DEFAULTS=dict(family='cross_sample_memory',target_scope='time',attention=True,
    main_recipe=None,width=16,neighbors=24,role_count=6,epochs=120,min_epochs=20,patience=25,
    eval_every=5,batch_size=128,learning_rate=.001,weight_decay=.003)


def validate_recipe(recipe):
    if set(recipe)-set(DEFAULTS): raise ValueError('Unknown fields')
    p={**DEFAULTS,**recipe}
    if type(p['role_count']) is not int or p['role_count'] not in (3,6): raise ValueError('role_count')
    if p['family']!=DEFAULTS['family'] or p['target_scope']!='time' or type(p['attention']) is not bool or not isinstance(p['main_recipe'],dict):
        raise ValueError('Invalid memory recipe')
    for k in ('width','neighbors','epochs','min_epochs','patience','eval_every','batch_size'):
        if type(p[k]) is not int or p[k]<1: raise ValueError(k)
    if p['min_epochs']>p['epochs'] or not 0<p['learning_rate']<=.03 or not 0<=p['weight_decay']<=1:
        raise ValueError('Invalid optimization budget')
    return p


def cross_roles(n,seed,role_count=6):
    if n<6: raise ValueError('Too few rows')
    blocks=np.array_split(np.random.default_rng(seed).permutation(n),role_count)
    return [(np.concatenate([blocks[j] for j in range(role_count) if j not in (k,(k+1)%role_count)]),
             blocks[k],blocks[(k+1)%role_count]) for k in range(role_count)]


def neighbors(query,bank,k,query_ids=None,bank_ids=None):
    query,bank=np.asarray(query,float),np.asarray(bank,float)
    if (query_ids is None)!=(bank_ids is None): raise ValueError('Both ID lists required')
    if k<1 or k>len(bank)-(1 if query_ids is not None else 0): raise ValueError('Invalid k')
    # Row-wise direct distances keep retrieval independent of query batching.
    d=((query[:,None,:]-bank[None,:,:])**2).mean(2)
    if query_ids is not None:
        d[np.asarray(query_ids)[:,None]==np.asarray(bank_ids)[None,:]]=np.inf
    ix=np.argsort(d,axis=1,kind='stable')[:,:k]
    return ix,np.take_along_axis(d,ix,1)


def _main_module():
    path=Path(__file__).resolve().parent.parent/'structural_dream_20260927_r07_crossfit/neural.py'
    spec=importlib.util.spec_from_file_location('_memory_exact_main',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def _stage(x,y,p,seed,names,stop=None,fixed_epochs=None):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    base=_main_module();n,d=x.shape
    selected=[list(names).index(name) for name in p['main_recipe']['input_features']]
    def teacher(ids):
        return base._fit_main(x[ids][:,selected],y[ids],p,seed,ids)
    c=x.mean(0);s=np.maximum(x.std(0),1e-6);z=(x-c)/s
    k=min(p['neighbors'],min(len(b) for _,b,_ in cross_roles(n,seed+701,p['role_count'])))
    bank_res=np.empty(n);anchor=np.empty(n);features=np.empty((n,k,3*d));distances=np.empty((n,k));values=np.empty((n,k));roles=[]
    for t,b,q in cross_roles(n,seed+701,p['role_count']):
        _,infer,_,_,meta=teacher(t)
        residual=y[b,1]-infer(x[b][:,selected]).reshape(-1)
        bank_res[b]=residual;anchor[q]=infer(x[q][:,selected]).reshape(-1)
        ix,di=neighbors(z[q],z[b],k)
        query=np.broadcast_to(z[q,None,:],(len(q),k,d));near=z[b][ix]
        features[q]=np.concatenate([query,near,query-near],2)
        distances[q]=di;values[q]=residual[ix]
        roles.append(dict(teacher=t.tolist(),bank=b.tolist(),query=q.tolist(),
                          main_state_sha256=meta['fitted_state_sha256'],main_selected_epochs=meta['selected_epochs']))
    _,infer_main,_,_,main_meta=teacher(np.arange(n))
    class Memory(nn.Module):
        def __init__(self):
            super().__init__();self.gate=nn.Parameter(torch.zeros(()))
            if p['attention']:
                self.score=nn.Sequential(nn.Linear(3*d,p['width']),nn.GELU(),nn.Linear(p['width'],1))
                nn.init.zeros_(self.score[-1].weight);nn.init.zeros_(self.score[-1].bias)
        def forward(self,f,di,v,a):
            logits=-di
            if p['attention']: logits=logits+self.score(f).squeeze(-1)
            return a+torch.tanh(self.gate)*(torch.softmax(logits,dim=1)*v).sum(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+907);model=Memory()
    def tensors(*a): return [torch.tensor(v,dtype=torch.float32) for v in a]
    tf,td,tv,ta,ty=tensors(features,distances,values,anchor,y[:,1])
    def infer(a,ids=None):
        az=(a-c)/s
        ix,di=neighbors(az,z,k,query_ids=ids,bank_ids=None if ids is None else np.arange(n))
        query=np.broadcast_to(az[:,None,:],(len(a),k,d));near=z[ix]
        f=np.concatenate([query,near,query-near],2)
        av=infer_main(a[:,selected]).reshape(-1)
        model.eval()
        with torch.no_grad(): out=model(*tensors(f,di,bank_res[ix],av)).numpy().astype(float)
        return np.maximum(out,1e-6)
    opt=torch.optim.AdamW(model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
    generator=torch.Generator().manual_seed(seed+911);denom=float(y[:,1].mean())
    # Zero correction is an eligible stopping choice, not forced extrapolation.
    selected_epoch=0;best=float('inf');stall=0;curve=[]
    if stop is not None: best=float(np.abs(infer(stop[0])-stop[1][:,1]).mean()/denom)
    curve.append(dict(epoch=0,inner_stop_wmape=None if stop is None else best,gate=0.))
    for epoch in range(1,(fixed_epochs if fixed_epochs is not None else p['epochs'])+1):
        model.train()
        for ix in torch.randperm(n,generator=generator).split(p['batch_size']):
            loss=(model(tf[ix],td[ix],tv[ix],ta[ix])-ty[ix]).abs().mean()/denom
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if epoch%p['eval_every']==0 or epoch==p['epochs'] or epoch==fixed_epochs:
            with torch.no_grad(): train_loss=float((model(tf,td,tv,ta)-ty).abs().mean()/denom)
            row=dict(epoch=epoch,role_training_wmape=train_loss,gate=float(torch.tanh(model.gate).detach()))
            if stop is not None:
                row['inner_stop_wmape']=float(np.abs(infer(stop[0])-stop[1][:,1]).mean()/denom)
                if row['inner_stop_wmape']<best-1e-6: best=row['inner_stop_wmape'];selected_epoch=epoch;stall=0
                else: stall+=p['eval_every']
            curve.append(row)
            if stop is not None and epoch>=p['min_epochs'] and stall>=p['patience']: break
    if fixed_epochs is not None: selected_epoch=fixed_epochs
    h=hashlib.sha256();h.update(base._state_hash(model).encode());h.update(main_meta['fitted_state_sha256'].encode());h.update(bank_res.tobytes());h.update(z.tobytes())
    return infer,dict(selected_epochs=selected_epoch,curve=curve,roles=roles,main=main_meta,
        fitted_state_sha256=h.hexdigest(),center=c.tolist(),scale=s.tolist(),
        gate=float(torch.tanh(model.gate).detach()),parameter_count=sum(v.numel() for v in model.parameters()),
        teacher_fraction=(p['role_count']-2)/p['role_count'],known_limitation='Teacher size remains below full main; role count also changes bank size, not a pure size causal experiment')


def fit_predict(recipe,x,y,xe,seed=260927,feature_names=None):
    from threadpoolctl import threadpool_limits
    p=validate_recipe(recipe);x,y,xe=map(lambda a:np.asarray(a,float),(x,y,xe))
    if len(x)<150 or y.shape!=(len(x),2) or xe.ndim!=2 or xe.shape[1]!=x.shape[1] or not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any() or feature_names is None:
        raise ValueError('Invalid memory inputs')
    order=np.random.default_rng(seed).permutation(len(x));k=int(np.ceil(.2*len(x)));tr,va=order[k:],order[:k]
    with threadpool_limits(limits=1):
        _,inner=_stage(x[tr],y[tr],p,seed,feature_names,stop=(x[va],y[va]))
        infer,meta=_stage(x,y,p,seed,feature_names,fixed_epochs=inner['selected_epochs'])
        pred=np.tile(np.median(y,axis=0),(len(xe),1));pred[:,1]=infer(xe)
        train=np.tile(np.median(y,axis=0),(len(x),1));train[:,1]=infer(x,np.arange(len(x)))
    meta.update(inner=inner,inner_train=tr.tolist(),inner_stop=va.tolist(),train_predictions=train,
        training_diagnostic='Self-neighbors excluded, full-main in-sample anchors; role loss reported separately',
        outer_evaluation_used_for_fitting=False,recipe=p)
    return pred,meta
