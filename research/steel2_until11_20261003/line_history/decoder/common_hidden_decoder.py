"""Shared complete physical-Time decoder of verified current-fit13 hidden bases.

Hidden arms never invoke the old median heads/log centers or parent Time.
Scalar-only is an explicitly different information control, not this mechanism.
"""
import copy
import types
import numpy as np
import torch
from torch import nn
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
from model_common import threads
from warm_scope import load_verified

DEFAULTS=dict(arm='joint_hidden',required_expert_count=13,basis_rank=8,
 max_epochs=80,patience=25,batch_size=128,learning_rate=.0003,
 weight_decay=.0003,warm_irls_steps=8)


class DecoderNet(nn.Module):
    def __init__(self,checkpoints,sources,names,arm):
        super().__init__();self.arm=arm;self.experts=nn.ModuleList();self.columns=[];self.centers=[];self.scales=[]
        for checkpoint,source in zip(checkpoints,sources):
            module=types.ModuleType('_fit_hidden_source');exec(compile(source,'<fit_hidden_source>','exec'),module.__dict__)
            recipe=module.validate_recipe(checkpoint['recipe']);cols=[list(names).index(n) for n in recipe['input_features']]
            net=module._model(len(cols),np.ones((2,2)),[1],recipe,checkpoint['seed']);net.load_state_dict(checkpoint['state_dict'])
            # Old prediction heads remain in sealed checkpoint provenance but
            # are unreachable from complete hidden decoder output.
            for head in ('median_head','lower_gap_head','upper_gap_head'):
                if hasattr(net,head):
                    for p in getattr(net,head).parameters():p.requires_grad_(False)
            if arm!='joint_hidden':
                for p in net.backbone.parameters():p.requires_grad_(False)
            self.experts.append(net);self.columns.append(cols);self.centers.append(np.asarray(checkpoint['center'],float));self.scales.append(np.asarray(checkpoint['scale'],float))
        self.decoder=None;self.group_center=[];self.group_scale=[];self.projection=[]
    def inputs(self,x):
        return [torch.tensor((x[:,cols]-mean)/scale,dtype=torch.float32) for cols,mean,scale in zip(self.columns,self.centers,self.scales)]
    def raw_groups(self,inputs):
        if self.arm=='scalar_only':
            out=[]
            for e,q in zip(self.experts,inputs):
                p=e(q);p=p[:,:,1] if p.ndim==3 else p
                out.append(p)
            return out
        # No e.forward(), old median_head, old log_center or scalar predictions.
        return [e.backbone(q).reshape(len(q),-1) for e,q in zip(self.experts,inputs)]
    def install_basis(self,basis,decoder_state=None):
        self.group_center=[torch.tensor(v,dtype=torch.float32) for v in basis['group_center']]
        self.group_scale=[torch.tensor(v,dtype=torch.float32) for v in basis['group_scale']]
        self.projection=[torch.tensor(v,dtype=torch.float32) for v in basis['projection']]
        self.register_buffer('feature_center',torch.tensor(basis['feature_center'],dtype=torch.float32))
        self.register_buffer('feature_scale',torch.tensor(basis['feature_scale'],dtype=torch.float32))
        self.decoder=nn.Linear(len(basis['feature_center']),1)
        if decoder_state is not None:self.decoder.load_state_dict(decoder_state)
    def common_features(self,inputs):
        groups=self.raw_groups(inputs);parts=[]
        for g,center,scale,projection in zip(groups,self.group_center,self.group_scale,self.projection):
            z=((g-center)/scale).clamp(-8,8);parts.append(z@projection)
        merged=torch.cat(parts,1)
        return (merged-self.feature_center)/self.feature_scale
    def forward(self,inputs):return self.decoder(self.common_features(inputs)).squeeze(1)


def build_basis(net,inputs,target,rank,seed):
    net.eval()
    with torch.no_grad():groups=[v.numpy().astype(float) for v in net.raw_groups(inputs)]
    centers=[];scales=[];projections=[];parts=[];summaries=[]
    for i,g in enumerate(groups):
        center=g.mean(0);scale=np.maximum(g.std(0),.01);z=np.clip((g-center)/scale,-8,8)
        if net.arm=='scalar_only':projection=np.eye(g.shape[1]);protected=None
        else:
            # Protected axis uses this stage's Time labels; it does not read the
            # old median head. Extra axes preserve residual hidden information.
            protected=np.linalg.solve(z.T@z/len(z)+.03*np.eye(z.shape[1]),z.T@target/len(z))
            norm=np.linalg.norm(protected)
            if norm<1e-10:protected=np.zeros(z.shape[1]);protected[0]=1.
            else:protected/=norm
            residual=z-(z@protected)[:,None]*protected[None,:]
            count=min(int(rank),len(z)-2,z.shape[1]-1)
            _,_,vt=randomized_svd(residual,n_components=count,n_iter=2,random_state=int(seed)+i)
            # Numerical orthogonalization protects the fitted target direction.
            extra=vt.T-protected[:,None]*(protected@vt.T)[None,:]
            extra,_=np.linalg.qr(extra)
            projection=np.c_[protected,extra[:,:count]]
        part=z@projection;centers.append(center);scales.append(scale);projections.append(projection);parts.append(part)
        summaries.append(dict(original_hidden_width=g.shape[1],retained_axes=projection.shape[1],
          protected_axis_from_current_fit_labels=protected is not None))
    merged=np.concatenate(parts,1);feature_center=merged.mean(0);feature_scale=np.maximum(merged.std(0),.05)
    common=(merged-feature_center)/feature_scale
    return dict(group_center=centers,group_scale=scales,projection=projections,
      feature_center=feature_center,feature_scale=feature_scale,summary=summaries),common


def warm_readout(features,target,steps,callback=None):
    a=np.c_[np.ones(len(features)),features];n,p=a.shape
    penalty=np.eye(p)*.01;penalty[0,0]=1e-8
    beta=np.linalg.solve(a.T@a/n+penalty,a.T@target/n)
    trace=[]
    def objective(b):return float(np.sqrt((a@b-target)**2+.05**2).mean()+.5*b@penalty@b)
    for iteration in range(1,int(steps)+1):
        if callback:callback()
        before=objective(beta);r=a@beta-target;w=1/np.sqrt(r*r+.05**2)
        proposal=np.linalg.solve((a.T*w)@a/n+penalty,a.T@(w*target)/n)
        fraction=1.;accepted=False
        for _ in range(16):
            candidate=beta+fraction*(proposal-beta);after=objective(candidate)
            if after<=before+1e-10:beta=candidate;accepted=True;break
            fraction*=.5
        trace.append(dict(iteration=iteration,objective_before=before,objective_after=objective(beta),accepted=accepted))
    return beta,trace


class CompleteDecoderModel:
    def __init__(self,config,names,checkpoints,sources,provenance,basis,center,scale,lower,decoder_state=None):
        self.config=config;self.names=list(names);self.checkpoints=checkpoints;self.sources=sources;self.provenance=provenance;self.basis=basis
        self.center=float(center);self.scale=float(scale);self.lower=float(lower)
        self.net=DecoderNet(checkpoints,sources,names,config['arm']);self.net.install_basis(basis,decoder_state)
    def raw_time(self,x):
        self.net.eval();out=[]
        with torch.no_grad():
            for start in range(0,len(x),128):out.append(self.net(self.net.inputs(np.asarray(x,float)[start:start+128])).numpy())
        return self.center+self.scale*np.concatenate(out)
    def predict(self,x,parent):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Matching Iron parent')
        p=np.asarray(parent,float).copy();p[:,1]=np.maximum(self.raw_time(x),self.lower);return p
    def diagnostics(self,x):
        return dict(stored_expert_count=len(self.checkpoints),full19_W07=False,
          decoder_width=len(self.basis['feature_center']),raw_Time_min=float(self.raw_time(x).min()),
          positive_floor_count=int((self.raw_time(x)<self.lower).sum()),basis_summary=self.basis['summary'],
          old_median_heads_used=self.config['arm']=='scalar_only',parent_Time_used=False)
    def save(self,path):
        torch.save({**{k:v for k,v in self.__dict__.items() if k!='net'},'state':self.net.state_dict()},path)
    @classmethod
    def load(cls,path):
        threads();d=torch.load(path,map_location='cpu',weights_only=False);state=d.pop('state');model=cls(**d);model.net.load_state_dict(state);return model


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection XOR frozen refit')
    if set(config)-set(DEFAULTS)-{'warm_entries','fit_idx','query_idx'}:raise ValueError('Unknown config')
    c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if c['arm'] not in ('scalar_only','frozen_hidden','joint_hidden'):raise ValueError('Unknown decoder arm')
    if selected_settings is not None and any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Mechanism changed')
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 1<=epochs<=150 or c['basis_rank']!=8 or c['warm_irls_steps']!=8:raise ValueError('Frozen tested prefix/basis/warmstart')
    x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
    if len(x)<12 or y.shape!=(len(x),2) or not all(np.isfinite(v).all() for v in (x,y,query_x)) or (y<=0).any():raise ValueError('Official fit domain')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
    checkpoints,sources,_,provenance=load_verified({**config,**c},x,query_x,names)
    center=float(np.median(y[:,1]));scale=max(float(y[:,1].std()),1e-4);lower=max(float(y[:,1].min())*.1,1e-4)
    torch.manual_seed(int(seed));net=DecoderNet(checkpoints,sources,names,c['arm']);inputs=net.inputs(x)
    with threadpool_limits(limits=1):
        basis,features=build_basis(net,inputs,(y[:,1]-center)/scale,c['basis_rank'],seed)
        beta,warmtrace=warm_readout(features,(y[:,1]-center)/scale,c['warm_irls_steps'],callback)
    decoder_state=dict(weight=torch.tensor(beta[None,1:],dtype=torch.float32),bias=torch.tensor(beta[:1],dtype=torch.float32))
    model=CompleteDecoderModel(c,names,checkpoints,sources,provenance,basis,center,scale,lower,decoder_state)
    params=[p for p in model.net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=c['learning_rate'],weight_decay=c['weight_decay'])
    inputs=model.net.inputs(x);truth=torch.tensor(y[:,1],dtype=torch.float32);loss_scale=float(y[:,1].mean())
    curves=[];best=float('inf');state=None;chosen=1;stale=0;rng=np.random.default_rng(seed)
    for epoch in range(1,epochs+1):
        if callback:callback()
        model.net.train();order=rng.permutation(len(x));losses=[]
        for start in range(0,len(x),c['batch_size']):
            if callback:callback()
            ix=order[start:start+c['batch_size']];opt.zero_grad()
            prediction=center+scale*model.net([q[ix] for q in inputs])
            risk=(prediction-truth[ix]).abs().mean()/loss_scale
            if not torch.isfinite(risk):raise FloatingPointError('Nonfinite complete decoder risk')
            risk.backward();nn.utils.clip_grad_norm_(params,5.);opt.step();losses.append(float(risk.detach()))
        row=dict(epoch=epoch,fit_physical_Time_WMAPE_objective=float(np.mean(losses)))
        if epoch==1:row.update(fit_only_warm_readout=warmtrace,fit_only_common_basis=basis['summary'])
        if selection_y is not None:
            value=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['inner_Time_MAE']=value
            if value<best-1e-8:best=value;state=copy.deepcopy(model.net.state_dict());chosen=epoch;stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:model.net.load_state_dict(state)
    diagnostics=model.diagnostics(x);curves[-1]['chosen_decoder_diagnostics']=diagnostics
    settings={**c,'epochs':chosen if selection_y is not None else epochs,
      'full19_W07':False,'stored_expert_count':len(checkpoints),'parent_Time_used':False,
      'old_median_heads_used':c['arm']=='scalar_only','all_body_gradients_enabled':c['arm']=='joint_hidden',
      'common_basis_rebuilt_on_current_fit':True,'parent_Iron_unchanged':True,
      'official_scores_used':False,'outer_labels_used':False,'target_order':['Iron','Time']}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,diagnostics=diagnostics,curves=curves)
