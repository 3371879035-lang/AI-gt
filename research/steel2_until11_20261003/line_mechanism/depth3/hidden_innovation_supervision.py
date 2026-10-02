"""Auxiliary label-origin intervention inside complete warm Time representation.

Shared post-message hidden -> independent signed Iron innovation decoder.
Time remains the complete normalized13 function with original median heads.
No product rate, Time pseudolabel, parent-Time residual, or PC claim.
"""
import copy
import numpy as np
import torch
from torch import nn
import sealed_warm_backbone as warm

DEFAULTS=dict(arm='innovation_joint',required_expert_count=13,
    auxiliary_max_epochs=60,auxiliary_patience=10,auxiliary_learning_rate=.001,
    max_epochs=40,patience=10,batch_size=128,learning_rate=.0003,weight_decay=.0003)
ARMS=('time_only','innovation_detached','innovation_joint','direct_Iron_joint')


def shared_forward(net,inputs,raw):
    hidden=[e.backbone(q) for e,q in zip(net.experts,inputs)]
    tokens=torch.stack([p(h.reshape(len(h),-1)) for p,h in zip(net.project,hidden)],1)
    context=torch.cat((tokens,net.raw_token(raw)[:,None,:]),1)
    messages,_=net.message(tokens,context,context,need_weights=False)
    hidden=[h+lift(messages[:,i]).reshape_as(h) for i,(h,lift) in enumerate(zip(hidden,net.lift))]
    values=torch.cat([(e.log_center+e.median_head(h)).clamp(-25,25).exp() for e,h in zip(net.experts,hidden)],1)
    time=(values.double()*net.coefficients).sum(1)
    # The auxiliary decoder receives the actual post-message states used by
    # median heads, including all bodies/context/message/lift parameters.
    features=torch.cat([p(h.reshape(len(h),-1)) for p,h in zip(net.project,hidden)],1)
    return time,features


def make_decoder(width,seed):
    torch.manual_seed(int(seed)+15485863)
    head=nn.Sequential(nn.Linear(width,64),nn.GELU(),nn.Linear(64,1))
    nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
    return head


class HiddenInnovationModel:
    def __init__(self,body,head,feature_center,feature_scale,label_center,label_scale,config):
        self.body=body;self.head=head;self.feature_center=feature_center;self.feature_scale=feature_scale
        self.label_center=float(label_center);self.label_scale=float(label_scale);self.config=config
    def auxiliary(self,features,detached=False):
        if detached:features=features.detach()
        z=(features-self.feature_center)/self.feature_scale
        return self.label_center+self.label_scale*self.head(z).squeeze(1).double()
    def predict(self,x,parent):
        if np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Matching parent Iron')
        self.body.net.eval();out=np.asarray(parent,float).copy();result=[]
        with torch.no_grad():
            for start in range(0,len(x),128):
                q=np.asarray(x,float)[start:start+128]
                t,_=shared_forward(self.body.net,self.body.net.inputs(q),self.body.raw(q));result.append(t.numpy())
        out[:,1]=np.concatenate(result);return out
    def auxiliary_prediction(self,x):
        self.body.net.eval();self.head.eval();result=[]
        with torch.no_grad():
            for start in range(0,len(x),128):
                q=np.asarray(x,float)[start:start+128]
                _,f=shared_forward(self.body.net,self.body.net.inputs(q),self.body.raw(q));result.append(self.auxiliary(f).numpy())
        return np.concatenate(result)
    def save(self,path):
        body={k:v for k,v in self.body.__dict__.items() if k!='net'}
        torch.save(dict(body=body,body_state=self.body.net.state_dict(),head_state=self.head.state_dict(),
            head_width=self.head[0].in_features,feature_center=self.feature_center,feature_scale=self.feature_scale,
            label_center=self.label_center,label_scale=self.label_scale,config=self.config),path)
    @classmethod
    def load(cls,path):
        warm.threads();v=torch.load(path,map_location='cpu',weights_only=False)
        body=warm.FullFunctionModel(**v['body']);body.net.load_state_dict(v['body_state'])
        head=make_decoder(v['head_width'],0);head.load_state_dict(v['head_state'])
        return cls(body,head,v['feature_center'],v['feature_scale'],v['label_center'],v['label_scale'],v['config'])


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    warm.threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection XOR refit')
    if set(config)-set(DEFAULTS)-{'warm_entries','fit_idx','query_idx'}:raise ValueError('Unknown config')
    c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if c['arm'] not in ARMS:raise ValueError('Unknown label/gradient boundary')
    if selected_settings is not None and any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Changed refit config')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<8 or x.shape[1]!=22 or query_x.shape[1]!=22 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):raise ValueError('Official shapes')
    if not all(np.isfinite(v).all() for v in (x,y,parent,query_x,query_parent)) or (y<=0).any():raise ValueError('Finite fit data')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
    aux_epochs=int(c['auxiliary_max_epochs'] if selected_settings is None else selected_settings['auxiliary_epochs'])
    time_epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=aux_epochs<=120 or not 0<=time_epochs<=100:raise ValueError('Frozen epoch bounds')
    cps,sources,coeff,provenance=warm.load_verified({**config,**c},x,query_x,names)
    ci=list(names).index('spout_no');ni=[i for i in range(22) if i!=ci]
    bc={**warm.DEFAULTS,**{k:c[k] for k in warm.DEFAULTS if k in c},'arm':'message_time'}
    body=warm.FullFunctionModel(bc,names,seed,cps,sources,coeff,provenance,x[:,ni].mean(0),
        np.maximum(x[:,ni].std(0),1e-5),np.unique(x[:,ci]),float(np.log(np.median(y[:,0]/y[:,1]))))
    body.net.eval();raw=body.raw(x);inputs=body.net.inputs(x);truth=torch.tensor(y,dtype=torch.float64);means=truth.mean(0)
    direct=c['arm']=='direct_Iron_joint'
    label=y[:,0] if direct else y[:,0]-parent[:,0]
    label_center=float(np.median(label));label_scale=max(float(np.std(label)),1e-5)
    # Cached frozen-body prelearning cannot consume Time optimizer/dropout RNG.
    def frozen_features(q):
        result=[]
        with torch.no_grad():
            for start in range(0,len(q),128):
                b=q[start:start+128];_,f=shared_forward(body.net,body.net.inputs(b),body.raw(b));result.append(f)
        return torch.cat(result)
    features=frozen_features(x);fc=features.mean(0);fs=features.std(0,unbiased=False).clamp_min(1e-5)
    model=HiddenInnovationModel(body,make_decoder(features.shape[1],seed),fc,fs,label_center,label_scale,c)
    target=torch.tensor(label,dtype=torch.float64);curves=[];aux_chosen=0;aux_stale=0
    with torch.no_grad():initial_aux=float((model.auxiliary(features)-target).abs().mean()/means[0])
    if selection_y is not None:
        qfeatures=frozen_features(query_x)
        qlabel=selection_y[:,0] if direct else selection_y[:,0]-query_parent[:,0]
        qtarget=torch.tensor(qlabel,dtype=torch.float64)
        def inner_aux_risk():
            with torch.no_grad():return float((model.auxiliary(qfeatures)-qtarget).abs().mean()/means[0])
        aux_best=inner_aux_risk();aux_initial_inner=aux_best;aux_state=copy.deepcopy(model.head.state_dict())
    aux_opt=torch.optim.AdamW(model.head.parameters(),lr=c['auxiliary_learning_rate'],weight_decay=c['weight_decay'])
    aux_rng=np.random.default_rng(int(seed)+32452843)
    curves.append(dict(stage='frozen_hidden_auxiliary',epoch=0,fit_Iron_origin_WMAPE=initial_aux))
    for epoch in range(1,aux_epochs+1):
        if callback:callback()
        order=aux_rng.permutation(len(x));losses=[]
        for start in range(0,len(x),c['batch_size']):
            if callback:callback()
            ix=order[start:start+c['batch_size']];aux_opt.zero_grad(set_to_none=True)
            loss=(model.auxiliary(features[ix])-target[ix]).abs().mean()/means[0]
            if not torch.isfinite(loss):raise FloatingPointError('Auxiliary head loss')
            loss.backward();nn.utils.clip_grad_norm_(model.head.parameters(),5.);aux_opt.step();losses.append(float(loss.detach()))
        row=dict(stage='frozen_hidden_auxiliary',epoch=epoch,fit_Iron_origin_WMAPE=float(np.mean(losses)))
        if selection_y is not None:
            value=inner_aux_risk();row['inner_Iron_origin_WMAPE']=value
            if value<aux_best-1e-8:aux_best=value;aux_chosen=epoch;aux_state=copy.deepcopy(model.head.state_dict());aux_stale=0
            else:aux_stale+=1
        curves.append(row)
        if selection_y is not None and aux_stale>=c['auxiliary_patience']:break
    if selection_y is not None:model.head.load_state_dict(aux_state)
    else:aux_chosen=aux_epochs
    with torch.no_grad():prelearned_head_fit=float((model.auxiliary(features)-target).abs().mean()/means[0])
    ready=(aux_best<aux_initial_inner-1e-8) if selection_y is not None else bool(selected_settings['auxiliary_ready'])
    enabled=bool(ready and c['arm']!='time_only')
    body_params=[p for n,p in body.net.named_parameters() if p.requires_grad and not n.startswith('rate.')]
    body_opt=torch.optim.AdamW(body_params,lr=c['learning_rate'],weight_decay=c['weight_decay'])
    # New optimizer for auxiliary head, separate moments and clipping: a detached
    # head cannot alter the Time update. Shared head capacity exists in controls.
    joint_head_opt=torch.optim.AdamW(model.head.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    torch.manual_seed(int(seed)+49979687);body_rng=np.random.default_rng(seed)
    time_best=float('inf');time_chosen=0;time_state=None;head_state=None;stale=0;first_gradient=None
    if selection_y is not None:
        time_best=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean())
        time_state=copy.deepcopy(body.net.state_dict());head_state=copy.deepcopy(model.head.state_dict())
    curves.append(dict(stage='Time',epoch=0,fit_Time_MAE=float(abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),auxiliary_enabled=enabled))
    for epoch in range(1,time_epochs+1):
        if callback:callback()
        body.net.train();model.head.train();order=body_rng.permutation(len(x));losses=[]
        for start in range(0,len(x),c['batch_size']):
            if callback:callback()
            ix=order[start:start+c['batch_size']];body_opt.zero_grad(set_to_none=True);joint_head_opt.zero_grad(set_to_none=True)
            t,f=shared_forward(body.net,[z[ix] for z in inputs],raw[ix]);primary=(t-truth[ix,1]).abs().mean()/means[1]
            auxiliary=(model.auxiliary(f,detached=c['arm']=='innovation_detached')-target[ix]).abs().mean()/means[0]
            loss=primary+(auxiliary if enabled else 0)
            if not torch.isfinite(loss):raise FloatingPointError('Joint hidden loss')
            if first_gradient is None and c['arm'] in ('innovation_joint','direct_Iron_joint'):
                a=torch.autograd.grad(primary,body_params,retain_graph=True,allow_unused=True)
                b=torch.autograd.grad(auxiliary,body_params,retain_graph=True,allow_unused=True)
                a=torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(body_params,a)])
                b=torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(body_params,b)])
                first_gradient=dict(cosine=float((a@b)/(a.norm()*b.norm()).clamp_min(1e-20)),
                    primary_norm=float(a.norm()),auxiliary_norm=float(b.norm()),
                    auxiliary_to_primary_norm_ratio=float(b.norm()/a.norm().clamp_min(1e-20)))
            loss.backward();nn.utils.clip_grad_norm_(body_params,5.);body_opt.step()
            if enabled:nn.utils.clip_grad_norm_(model.head.parameters(),5.);joint_head_opt.step()
            losses.append(float(loss.detach()))
        row=dict(stage='Time',epoch=epoch,fit_objective=float(np.mean(losses)))
        if selection_y is not None:
            value=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['inner_Time_MAE']=value
            if value<time_best-1e-8:
                time_best=value;time_chosen=epoch;time_state=copy.deepcopy(body.net.state_dict());head_state=copy.deepcopy(model.head.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if time_state is not None:body.net.load_state_dict(time_state);model.head.load_state_dict(head_state)
    with torch.no_grad():prelearned_fit=float((model.auxiliary(features)-target).abs().mean()/means[0])
    settings={**c,'epochs':time_chosen if selection_y is not None else time_epochs,'auxiliary_epochs':aux_chosen,
        'auxiliary_ready':bool(ready),'auxiliary_enabled':enabled,'outer_labels_used':False,'parent_Time_used':False,
        'parent_Iron_unchanged':True,'stored_expert_count':len(cps),'full19_W07':False,'auxiliary_label_origin':'direct_Iron' if direct else 'legal_OOF_Iron_innovation'}
    diagnostics=dict(initial_frozen_hidden_auxiliary_WMAPE=initial_aux,
        prelearned_frozen_hidden_auxiliary_WMAPE=prelearned_head_fit,
        chosen_head_on_original_frozen_hidden_auxiliary_WMAPE=prelearned_fit,
        first_Time_auxiliary_gradient=first_gradient,auxiliary_body_gradient_detached=c['arm']=='innovation_detached',
        Time_output_origin='Complete normalized13 expert hidden-message function; original median heads retained',
        auxiliary_not_deployed=True,gradient_paths='Shared expert bodies and project/context/message/lift; independent signed decoder. No product or Time denominator.')
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings=settings,curves=curves,diagnostics=diagnostics)
