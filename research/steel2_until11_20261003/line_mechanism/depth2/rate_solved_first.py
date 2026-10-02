"""Fit-label-clamped rate learning, then fixed-nuisance Time supervision.

This is supervised staged credit assignment, not predictive coding. The Time
function is exactly the B05 13-expert hidden-message backbone. Its original
median heads remain; this module is not the upcoming common decoder.
"""
from pathlib import Path
import copy
import numpy as np
import torch
from torch import nn
import sealed_warm_backbone as warm

DEFAULTS=dict(arm='solved_rate_guarded_joint',required_expert_count=13,
    rate_max_epochs=60,rate_patience=10,rate_learning_rate=.001,
    max_epochs=40,patience=10,batch_size=128,learning_rate=.0003,
    weight_decay=.0003)
ARMS=('solved_rate_time_only','solved_rate_joint',
      'solved_rate_guarded_joint','constant_rate_joint')


class RateSolvedModel:
    def __init__(self,body,rate,rate_center,config):
        self.body=body;self.rate=rate;self.rate_center=float(rate_center);self.config=config
    def rate_tensor(self,raw):
        return (self.rate(raw).squeeze(1)+self.rate_center).clamp(-15,15).exp()
    def predict(self,x,parent):return self.body.predict(x,parent)
    def rate_prediction(self,x):
        self.rate.eval()
        with torch.no_grad():
            return np.concatenate([self.rate_tensor(self.body.raw(np.asarray(x)[s:s+128])).numpy()
                                   for s in range(0,len(x),128)])
    def save(self,path):
        body={k:v for k,v in self.body.__dict__.items() if k!='net'}
        torch.save(dict(body=body,body_state=self.body.net.state_dict(),
            rate_state=self.rate.state_dict(),rate_width=self.rate[0].in_features,
            rate_center=self.rate_center,config=self.config),path)
    @classmethod
    def load(cls,path):
        warm.threads();v=torch.load(path,map_location='cpu',weights_only=False)
        body=warm.FullFunctionModel(**v['body']);body.net.load_state_dict(v['body_state'])
        rate=make_rate(v['rate_width'],0);rate.load_state_dict(v['rate_state'])
        for p in rate.parameters():p.requires_grad_(False)
        return cls(body,rate,v['rate_center'],v['config'])


def make_rate(width,seed):
    # A raw-feature-only nuisance function cannot move when Time hidden moves.
    torch.manual_seed(int(seed)+7919)
    rate=nn.Sequential(nn.Linear(width,32),nn.GELU(),nn.Linear(32,1))
    nn.init.zeros_(rate[-1].weight);nn.init.zeros_(rate[-1].bias)
    return rate


def clamped_rate_loss(rate,true_time,true_iron,iron_mean):
    return (true_time.detach()*rate-true_iron).abs().mean()/iron_mean


def zeros_or_grads(parameters,loss,retain_graph=False):
    values=torch.autograd.grad(loss,parameters,retain_graph=retain_graph,allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for p,g in zip(parameters,values)]


def gradient_diagnostic(primary,auxiliary):
    dot=sum(float((a*b).sum()) for a,b in zip(primary,auxiliary))
    nt=sum(float(a.square().sum()) for a in primary)**.5
    na=sum(float(a.square().sum()) for a in auxiliary)**.5
    return dict(primary_norm=nt,auxiliary_norm=na,
        auxiliary_to_primary_norm_ratio=na/max(nt,1e-20),
        cosine=dot/max(nt*na,1e-20),raw_joint_direction_multiplier=1+dot/max(nt*nt,1e-20))


def optimizer_step(opt,parameters,gradients):
    opt.zero_grad(set_to_none=True)
    for p,g in zip(parameters,gradients):p.grad=g.clone()
    nn.utils.clip_grad_norm_(parameters,5.)
    opt.step()


def protected_adamw_step(opt,parameters,primary,auxiliary):
    """Compare actual proposed AdamW displacement to a primary-only proposal.

    Both proposals begin at identical parameters AND optimizer moments. Accept
    joint only when its dot with the current primary gradient is no worse than
    primary-only and <=0. This is a first-order minibatch direction condition;
    no claim about finite-step risk, inner/outer scores, or future momentum.
    """
    before=[p.detach().clone() for p in parameters]
    state=copy.deepcopy(opt.state_dict())
    def restore():
        with torch.no_grad():
            for p,v in zip(parameters,before):p.copy_(v)
        opt.load_state_dict(copy.deepcopy(state))
    def direction():
        return sum(float((g*(p.detach()-v)).sum()) for g,p,v in zip(primary,parameters,before))
    optimizer_step(opt,parameters,primary)
    primary_direction=direction()
    restore()
    optimizer_step(opt,parameters,[a+b for a,b in zip(primary,auxiliary)])
    joint_direction=direction()
    if joint_direction<=min(primary_direction,0.):
        choice='joint'
    else:
        restore()
        if primary_direction<=0.:
            optimizer_step(opt,parameters,primary);choice='primary'
        else:
            # Do not retain the rejected proposal's parameters or moments.
            opt.zero_grad(set_to_none=True);choice='no_step'
    return dict(choice=choice,primary_proposal_direction=primary_direction,
                joint_proposal_direction=joint_direction,
                committed_direction=direction())


def rate_diagnostics(model,raw,truth,iron_mean):
    model.rate.eval()
    with torch.no_grad():
        rate=model.rate_tensor(raw);observed=truth[:,0]/truth[:,1]
        constant=torch.full_like(rate,np.exp(model.rate_center))
        return dict(clamped_fit_Iron_WMAPE=float(clamped_rate_loss(rate,truth[:,1],truth[:,0],iron_mean)),
            constant_clamped_fit_Iron_WMAPE=float(clamped_rate_loss(constant,truth[:,1],truth[:,0],iron_mean)),
            predicted_rate_std=float(rate.std(unbiased=False)),
            observed_fit_rate_std=float(observed.std(unbiased=False)),
            observed_log_rate_MAE=float((rate.log()-observed.log()).abs().mean()))


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    warm.threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection XOR frozen refit')
    if set(config)-set(DEFAULTS)-{'warm_entries','fit_idx','query_idx'}:raise ValueError('Unknown config')
    c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if c['arm'] not in ARMS:raise ValueError('Unknown supervision arm')
    if selected_settings is not None and any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Refit config changed')
    x,y,query_x=[np.asarray(v,float) for v in (x,y,query_x)]
    if len(x)<8 or x.shape[1]!=22 or query_x.shape[1]!=22 or y.shape!=(len(x),2):raise ValueError('Official shapes')
    if not all(np.isfinite(v).all() for v in (x,y,query_x)) or (y<=0).any():raise ValueError('Finite positive fit targets')
    if np.asarray(parent).shape!=y.shape or np.asarray(query_parent).shape!=(len(query_x),2):raise ValueError('Matching parents')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
    rate_epochs=int(c['rate_max_epochs'] if selected_settings is None else selected_settings['rate_epochs'])
    body_epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=rate_epochs<=120 or not 0<=body_epochs<=100:raise ValueError('Frozen epoch bounds')
    cps,sources,coeff,provenance=warm.load_verified({**config,**c},x,query_x,names)
    ci=list(names).index('spout_no');ni=[i for i in range(22) if i!=ci]
    bc={**warm.DEFAULTS,**{k:c[k] for k in warm.DEFAULTS if k in c},'arm':'message_time'}
    center=x[:,ni].mean(0);scale=np.maximum(x[:,ni].std(0),1e-5);levels=np.unique(x[:,ci])
    rate_center=float(np.log(np.median(y[:,0]/y[:,1])))
    body=warm.FullFunctionModel(bc,names,seed,cps,sources,coeff,provenance,center,scale,levels,rate_center)
    raw=body.raw(x);truth=torch.tensor(y,dtype=torch.float64);means=truth.mean(0)
    model=RateSolvedModel(body,make_rate(raw.shape[1],seed),rate_center,c)
    curves=[];initial=rate_diagnostics(model,raw,truth,means[0]);rate_chosen=0
    if c['arm']=='constant_rate_joint':rate_epochs=0
    if selection_y is not None:
        inner=torch.tensor(selection_y,dtype=torch.float64);qraw=body.raw(query_x)
        def inner_rate_risk():
            with torch.no_grad():return float(clamped_rate_loss(model.rate_tensor(qraw),inner[:,1],inner[:,0],means[0]))
        rate_best=inner_rate_risk();rate_initial_inner=rate_best;rate_state=copy.deepcopy(model.rate.state_dict())
    rate_opt=torch.optim.AdamW(model.rate.parameters(),lr=c['rate_learning_rate'],weight_decay=c['weight_decay'])
    rate_rng=np.random.default_rng(int(seed)+104729);rate_stale=0
    curves.append(dict(stage='clamped_rate',epoch=0,fit_rate=initial))
    for epoch in range(1,rate_epochs+1):
        if callback:callback()
        model.rate.train();order=rate_rng.permutation(len(x));losses=[]
        for start in range(0,len(x),c['batch_size']):
            if callback:callback()
            ix=order[start:start+c['batch_size']];rate_opt.zero_grad(set_to_none=True)
            loss=clamped_rate_loss(model.rate_tensor(raw[ix]),truth[ix,1],truth[ix,0],means[0])
            if not torch.isfinite(loss):raise FloatingPointError('Rate objective')
            loss.backward();nn.utils.clip_grad_norm_(model.rate.parameters(),5.);rate_opt.step();losses.append(float(loss.detach()))
        row=dict(stage='clamped_rate',epoch=epoch,fit_clamped_Iron_WMAPE=float(np.mean(losses)))
        if selection_y is not None:
            value=inner_rate_risk();row['inner_clamped_Iron_WMAPE']=value
            if value<rate_best-1e-8:rate_best=value;rate_chosen=epoch;rate_state=copy.deepcopy(model.rate.state_dict());rate_stale=0
            else:rate_stale+=1
        curves.append(row)
        if selection_y is not None and rate_stale>=c['rate_patience']:break
    if selection_y is not None:model.rate.load_state_dict(rate_state)
    else:rate_chosen=rate_epochs
    for p in model.rate.parameters():p.requires_grad_(False)
    fixed_rate=model.rate_tensor(raw).detach();rate_fit=rate_diagnostics(model,raw,truth,means[0])
    rate_ready=(rate_best<rate_initial_inner-1e-8) if selection_y is not None else bool(selected_settings['rate_ready'])
    # Epoch0 remains a lawful fallback. Readiness is an inner-validation gain,
    # not evidence that the conditional rate is correctly calibrated.
    auxiliary_enabled=(c['arm']=='constant_rate_joint') or (rate_ready and c['arm']!='solved_rate_time_only')
    params=[p for name,p in body.net.named_parameters() if p.requires_grad and not name.startswith('rate.')]
    opt=torch.optim.AdamW(params,lr=c['learning_rate'],weight_decay=c['weight_decay'])
    inputs=body.net.inputs(x);body_rng=np.random.default_rng(seed)
    time_best=float('inf');time_chosen=0;time_state=None;time_stale=0;guard_counts=dict(joint=0,primary=0,no_step=0)
    initial_time=float(abs(model.predict(x,parent)[:,1]-y[:,1]).mean())
    first_gradient=None
    if selection_y is not None:
        time_best=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());time_state=copy.deepcopy(body.net.state_dict())
    curves.append(dict(stage='Time',epoch=0,fit_Time_MAE=initial_time,rate_fit=rate_fit,
                       auxiliary_enabled=auxiliary_enabled))
    for epoch in range(1,body_epochs+1):
        if callback:callback()
        body.net.train();order=body_rng.permutation(len(x));losses=[]
        for start in range(0,len(x),c['batch_size']):
            if callback:callback()
            ix=order[start:start+c['batch_size']]
            t,_,_=body.net([z[ix] for z in inputs],raw[ix],body.rate_center)
            primary=(t-truth[ix,1]).abs().mean()/means[1]
            auxiliary=(t*fixed_rate[ix]-truth[ix,0]).abs().mean()/means[0]
            if not torch.isfinite(primary+auxiliary):raise FloatingPointError('Time objective')
            gt=zeros_or_grads(params,primary,retain_graph=True)
            ga=zeros_or_grads(params,auxiliary)
            if first_gradient is None:first_gradient=gradient_diagnostic(gt,ga)
            if auxiliary_enabled and c['arm']=='solved_rate_guarded_joint':
                step=protected_adamw_step(opt,params,gt,ga);guard_counts[step['choice']]+=1
            else:optimizer_step(opt,params,[a+b if auxiliary_enabled else a for a,b in zip(gt,ga)])
            losses.append(float((primary+(auxiliary if auxiliary_enabled else 0)).detach()))
        row=dict(stage='Time',epoch=epoch,fit_objective=float(np.mean(losses)))
        if selection_y is not None:
            value=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['inner_Time_MAE']=value
            if value<time_best-1e-8:time_best=value;time_chosen=epoch;time_state=copy.deepcopy(body.net.state_dict());time_stale=0
            else:time_stale+=1
        curves.append(row)
        if selection_y is not None and time_stale>=c['patience']:break
    if time_state is not None:body.net.load_state_dict(time_state)
    settings={**c,'epochs':time_chosen if selection_y is not None else body_epochs,
        'rate_epochs':rate_chosen,'rate_ready':bool(rate_ready),'auxiliary_enabled':bool(auxiliary_enabled),
        'outer_labels_used':False,'parent_Time_used':False,'parent_Iron_unchanged':True,
        'stored_expert_count':len(cps),'full19_W07':False,'rate_uses_raw_inputs_only':True}
    diagnostics=dict(initial_fit_rate=initial,chosen_fit_rate=rate_fit,
        initial_Time_gradient=first_gradient,guard_counts=guard_counts,
        rate_frozen_during_Time_training=True,source_is_same_B05_medianheads=True,
        guard_claim='Actual AdamW proposal primary-gradient dot condition only; no finite-step risk or score guarantee')
    return dict(model=model,prediction=model.predict(query_x,query_parent),
        train_prediction=model.predict(x,parent),selected_settings=settings,curves=curves,diagnostics=diagnostics)
