"""Complete fit-bound Time function with cross-expert hidden messages.

Uses the manifest's exact stored Time subset (currently13, NOT fullW07's19).
All expert bodies/median heads can move; parent Time is never used. Iron remains
the matching comparison parent. Auxiliary Iron is fit-only joint supervision.
"""
from pathlib import Path
import copy
import hashlib
import json
import types
import numpy as np
import torch
from torch import nn
from model_common import threads

DEFAULTS=dict(arm='message_time',required_expert_count=13,max_epochs=60,
             patience=20,batch_size=128,learning_rate=.0003,weight_decay=.0003)
ARMS=('frozen_function','body_control','message_time','message_aux_detached','message_joint')


def verify_bytes(entry,kind):
    p=Path(entry[kind+'_path']);raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry[kind+'_sha256']:raise ValueError('Changed '+kind)
    return raw


def load_verified(config,x,query_x,names):
    entries=config.get('warm_entries');fit=config.get('fit_idx');query=config.get('query_idx')
    if entries is None or fit is None or query is None:raise ValueError('Stage exactrows and entries required')
    if len(fit)!=len(x) or len(query)!=len(query_x) or len(set(fit))!=len(fit) or len(set(query))!=len(query) or set(fit)&set(query):raise ValueError('Stage fit/query index mismatch')
    if len(entries)!=int(config['required_expert_count']):raise ValueError('Stored expert count differs; never call13 full19')
    if len({e['checkpoint_sha256'] for e in entries})!=len(entries):raise ValueError('Duplicate weights')
    checkpoints=[];sources=[];coeff=[];provenance=[]
    for entry in entries:
        metadata=json.loads(verify_bytes(entry,'metadata').decode('utf-8-sig'))
        if metadata.get('fit_idx')!=list(fit):raise ValueError('Ordered training rows differ')
        if metadata.get('evaluation_labels_used') is not False or metadata.get('fitted_full_data_model_loaded',False) or metadata.get('query_target_fields',False):raise ValueError('Query/deployment weights prohibited')
        if 'inner_train_global_idx' in metadata and 'inner_stop_global_idx' in metadata:
            inner=set(metadata['inner_train_global_idx']);stop=set(metadata['inner_stop_global_idx'])
            if inner&stop or inner|stop!=set(fit):raise ValueError('Warm epoch selection escaped its current fit')
        if metadata.get('source_sha256')!=entry['source_sha256'] or metadata.get('weights_sha256')!=entry['checkpoint_sha256']:raise ValueError('Metadata content binding differs')
        verify_bytes(entry,'checkpoint');source=verify_bytes(entry,'source').decode('utf-8-sig')
        checkpoint=torch.load(entry['checkpoint_path'],map_location='cpu',weights_only=True)
        if checkpoint['cols']!=[1]:raise ValueError('This module supports stored Time expert representations only')
        columns=[list(names).index(n) for n in checkpoint['recipe']['input_features']]
        raw=np.asarray(x,float)[:,columns]
        # Check original stage preprocessing against supplied official fit rows.
        expected_scale=np.where(raw.std(0)>1e-8,raw.std(0),1.)
        if not np.allclose(checkpoint['center'],raw.mean(0),rtol=1e-10,atol=1e-8) or not np.allclose(checkpoint['scale'],expected_scale,rtol=1e-10,atol=1e-8):raise ValueError('Checkpoint fit-input statistics differ')
        coefficient=float(entry['coefficient'])
        if not np.isfinite(coefficient) or coefficient<=0:raise ValueError('Positive stored-subset coefficients required')
        checkpoints.append(checkpoint);sources.append(source);coeff.append(coefficient)
        provenance.append({k:entry[k] for k in ('member_id','checkpoint_sha256','metadata_sha256','source_sha256')})
    coefficients=np.asarray(coeff,float);coefficients/=coefficients.sum()
    return checkpoints,sources,coefficients,provenance


class ReassembledNet(nn.Module):
    def __init__(self,checkpoints,sources,names,coefficients,raw_width,arm,seed):
        super().__init__();self.arm=arm;self.experts=nn.ModuleList();self.columns=[];self.centers=[];self.scales=[];self.shapes=[]
        # Keep the exact fit-trained experts' full functions and variable shapes.
        for checkpoint,source in zip(checkpoints,sources):
            module=types.ModuleType('_sealed_official_fit_distribution')
            exec(compile(source,'<sealed_fit_source>','exec'),module.__dict__)
            p=module.validate_recipe(checkpoint['recipe']);cols=[list(names).index(n) for n in p['input_features']]
            if p['mode'] not in ('median_mae','auxiliary_quantiles'):raise ValueError('Stored mode')
            net=module._model(len(cols),np.ones((2,2)),[1],p,checkpoint['seed']);net.load_state_dict(checkpoint['state_dict'])
            for field in ('lower_gap_head','upper_gap_head'):
                if hasattr(net,field):
                    for parameter in getattr(net,field).parameters():parameter.requires_grad_(False)
            self.experts.append(net);self.columns.append(cols);self.centers.append(np.asarray(checkpoint['center'],float));self.scales.append(np.asarray(checkpoint['scale'],float))
            with torch.no_grad():h=net.backbone(torch.zeros(1,len(cols)))
            self.shapes.append(tuple(h.shape[1:]))
        torch.manual_seed(int(seed))
        self.project=nn.ModuleList([nn.Linear(int(np.prod(shape)),16) for shape in self.shapes])
        self.raw_token=nn.Linear(raw_width,16)
        self.message=nn.MultiheadAttention(16,2,batch_first=True)
        self.lift=nn.ModuleList([nn.Linear(16,int(np.prod(shape)),bias=False) for shape in self.shapes])
        for layer in self.lift:nn.init.zeros_(layer.weight)
        self.rate=nn.Sequential(nn.Linear(raw_width+16,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.rate[-1].weight);nn.init.zeros_(self.rate[-1].bias)
        self.register_buffer('coefficients',torch.tensor(coefficients,dtype=torch.float64))
        if arm in ('body_control','frozen_function'):
            for part in (self.project,self.raw_token,self.message,self.lift):
                for p in part.parameters():p.requires_grad_(False)
        if arm not in ('message_aux_detached','message_joint'):
            for p in self.rate.parameters():p.requires_grad_(False)
        if arm=='frozen_function':
            for p in self.parameters():p.requires_grad_(False)
    def inputs(self,x):
        return [torch.tensor((x[:,c]-m)/s,dtype=torch.float32) for c,m,s in zip(self.columns,self.centers,self.scales)]
    def forward(self,inputs,raw,rate_center):
        hidden=[e.backbone(q) for e,q in zip(self.experts,inputs)]
        tokens=torch.stack([p(h.reshape(len(h),-1)) for p,h in zip(self.project,hidden)],1)
        enabled=self.arm.startswith('message')
        if enabled:
            # A nominal-safe token of all22 official fields supplies omitted
            # context before each expert's median readout, never query labels.
            context=torch.cat((tokens,self.raw_token(raw)[:,None,:]),1)
            messages,attention=self.message(tokens,context,context,need_weights=True)
            hidden=[h+lift(messages[:,i]).reshape_as(h) for i,(h,lift) in enumerate(zip(hidden,self.lift))]
        else:attention=torch.zeros((len(raw),len(hidden),len(hidden)))
        values=torch.cat([(e.log_center+e.median_head(h)).clamp(-25,25).exp() for e,h in zip(self.experts,hidden)],1)
        time=(values.double()*self.coefficients).sum(1)
        summary=tokens.mean(1)
        if self.arm=='message_aux_detached':summary=summary.detach()
        rate=(self.rate(torch.cat((raw,summary),1)).squeeze(1)+rate_center).clamp(-15,15).exp()
        return time,rate,dict(member_values=values,attention=attention,tokens=tokens)


def physical_loss(time,rate,y,means,arm):
    risk=(time-y[:,1]).abs().mean()/means[1]
    if arm in ('message_aux_detached','message_joint'):
        time_for_iron=time.detach() if arm=='message_aux_detached' else time
        risk=risk+(time_for_iron*rate-y[:,0]).abs().mean()/means[0]
    return risk


class FullFunctionModel:
    def __init__(self,config,names,seed,checkpoints,sources,coefficients,provenance,raw_center,raw_scale,levels,rate_center):
        self.config=config;self.names=list(names);self.seed=int(seed);self.checkpoints=checkpoints;self.sources=sources;self.coefficients=coefficients;self.provenance=provenance
        self.raw_center=raw_center;self.raw_scale=raw_scale;self.levels=levels;self.rate_center=rate_center
        self.construct()
    def construct(self):
        self.net=ReassembledNet(self.checkpoints,self.sources,self.names,self.coefficients,21+len(self.levels)+1,self.config['arm'],self.seed)
    def raw(self,x):
        ci=self.names.index('spout_no');ni=[i for i in range(22) if i!=ci]
        z=np.clip((np.asarray(x)[:,ni]-self.raw_center)/self.raw_scale,-8,8)
        cat=np.asarray(x)[:,ci];oh=np.column_stack([cat==v for v in self.levels]);unknown=~np.any(oh,1)
        return torch.tensor(np.c_[z,oh,unknown],dtype=torch.float32)
    def time_and_rate(self,x):
        self.net.eval();time=[];rate=[]
        with torch.no_grad():
            for start in range(0,len(x),128):
                batch=np.asarray(x,float)[start:start+128];t,r,_=self.net(self.net.inputs(batch),self.raw(batch),self.rate_center);time.append(t.numpy());rate.append(r.numpy())
        return np.concatenate(time),np.concatenate(rate)
    def predict(self,x,parent):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Matching Iron parent required')
        t,_=self.time_and_rate(x);out=np.asarray(parent,float).copy();out[:,1]=t
        return out
    def diagnostics(self,x):
        q=np.asarray(x,float)[:64];self.net.eval()
        with torch.no_grad():
            t,r,trace=self.net(self.net.inputs(q),self.raw(q),self.rate_center)
            initial=[]
            for checkpoint,source,cols,center,scale in zip(self.checkpoints,self.sources,self.net.columns,self.net.centers,self.net.scales):
                module=types.ModuleType('_sealed_anchor');exec(compile(source,'<sealed_fit_source>','exec'),module.__dict__)
                p=checkpoint['recipe'];anchor=module._model(len(cols),np.ones((2,2)),[1],p,checkpoint['seed']);anchor.load_state_dict(checkpoint['state_dict']);anchor.eval()
                value=anchor(torch.tensor((q[:,cols]-center)/scale,dtype=torch.float32));value=value[:,:,1] if value.ndim==3 else value;initial.append(value[:,0])
            frozen=(torch.stack(initial,1).double()*self.net.coefficients).sum(1)
        return dict(stored_Time_expert_count=len(self.checkpoints),full19_W07=False,
          full_Time_function_motion_from_original_subset=float(abs(t-frozen).mean()),
          message_lift_norm=[float(layer.weight.norm()) for layer in self.net.lift],
          member_disagreement_std=float(trace['member_values'].std(1,unbiased=False).mean()),
          aux_product_Iron_mean=float((t*r).mean()),parent_Time_used=False)
    def save(self,path):
        torch.save({**{k:v for k,v in self.__dict__.items() if k!='net'},'state':self.net.state_dict()},path)
    @classmethod
    def load(cls,path):
        threads();d=torch.load(path,map_location='cpu',weights_only=False);state=d.pop('state');obj=cls(**d);obj.net.load_state_dict(state);return obj


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection XOR frozen refit')
    if set(config)-set(DEFAULTS)-{'warm_entries','fit_idx','query_idx'}:raise ValueError('Unknown config')
    c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if c['arm'] not in ARMS:raise ValueError('Unknown structural arm')
    if selected_settings is not None and any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Mechanism differs on refit')
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 1<=epochs<=150:raise ValueError('Positive frozen epoch')
    x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
    if len(x)<8 or x.shape[1]!=22 or y.shape!=(len(x),2) or not all(np.isfinite(v).all() for v in (x,y,query_x)) or (y<=0).any():raise ValueError('Finite official stage data')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
    checkpoints,sources,coef,provenance=load_verified({**config,**c},x,query_x,names)
    ci=list(names).index('spout_no');ni=[i for i in range(22) if i!=ci]
    center=x[:,ni].mean(0);scale=np.maximum(x[:,ni].std(0),1e-5);levels=np.unique(x[:,ci])
    rate_center=float(np.log(np.median(y[:,0]/y[:,1])))
    model=FullFunctionModel(c,names,seed,checkpoints,sources,coef,provenance,center,scale,levels,rate_center)
    inputs=model.net.inputs(x);raw=model.raw(x);truth=torch.tensor(y,dtype=torch.float64);means=truth.mean(0)
    rate_params=[p for p in model.net.rate.parameters() if p.requires_grad];rate_ids={id(p) for p in rate_params}
    body_params=[p for p in model.net.parameters() if p.requires_grad and id(p) not in rate_ids]
    params=body_params+rate_params;opt=torch.optim.AdamW(params,lr=c['learning_rate'],weight_decay=c['weight_decay']) if params else None
    rng=np.random.default_rng(seed);curves=[];best=float('inf');chosen=1;state=None;stale=0
    for epoch in range(1,epochs+1):
        if callback:callback()
        model.net.train();losses=[];order=rng.permutation(len(x))
        for start in range(0,len(x),c['batch_size']):
            if callback:callback()
            ix=order[start:start+c['batch_size']]
            if opt is not None:opt.zero_grad()
            t,r,_=model.net([z[ix] for z in inputs],raw[ix],rate_center)
            loss=physical_loss(t,r,truth[ix],means,c['arm'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite full-function loss')
            if opt is not None:
                loss.backward();nn.utils.clip_grad_norm_(body_params,5.)
                if rate_params:nn.utils.clip_grad_norm_(rate_params,5.)
                opt.step()
            losses.append(float(loss.detach()))
        row=dict(epoch=epoch,fit_physical_objective=float(np.mean(losses)))
        if epoch==1 or epoch%10==0 or epoch==epochs:row['fit_function_diagnostics']=model.diagnostics(x)
        if selection_y is not None:
            pred=model.predict(query_x,query_parent);value=float(abs(pred[:,1]-selection_y[:,1]).mean())
            row['inner_Time_MAE']=value
            if value<best-1e-8:best=value;chosen=epoch;state=copy.deepcopy(model.net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if opt is None or (selection_y is not None and stale>=c['patience']):break
    if state is not None:model.net.load_state_dict(state)
    curves[-1]['chosen_checkpoint_diagnostics']=model.diagnostics(x)
    settings={**c,'epochs':chosen if selection_y is not None else epochs,'parent_Time_used':False,
      'parent_Iron_unchanged':True,'stored_expert_count':len(checkpoints),'full19_W07':False,
      'all_expert_bodies_and_median_heads_trainable':c['arm']!='frozen_function',
      'new_mechanism_inside_hidden_function_not_parent_delta':True,'official_scores_used':False,
      'outer_labels_used':False,'target_order':['Iron','Time']}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,
                diagnostics=model.diagnostics(x),curves=curves)
