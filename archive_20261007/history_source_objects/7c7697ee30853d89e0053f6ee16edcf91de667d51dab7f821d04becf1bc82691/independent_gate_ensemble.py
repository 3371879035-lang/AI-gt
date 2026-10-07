"""Independent learned field structures, bootstrap heads and ensemble risk.

Four genuinely separate encoders and 22-field gate vectors; no shared weight
matrix/BatchEnsemble, frozen W07 hidden teacher, query labels or pretrained
weights. Uses the independently implemented hard-concrete field mechanism.
"""
import copy,math
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor,threads
from tangent_specialization import TangentNet
from field_presence_learning import concrete_gate,presence_probability,deterministic_gate,apply_fields

DEFAULTS=dict(backbone='mlp',gate_mode='learned',coupled=True,members=4,
    width=256,latent=16,attention_width=32,temperature=2/3,stretch_low=-.1,
    stretch_high=1.1,initial_presence=.95,field_cost=.003,member_weight=.5,
    lr=.001,gate_lr=.01,weight_decay=.001,batch_size=128,max_epochs=220,patience=30)

class EnsembleNet(nn.Module):
    def __init__(self,din,c):
        super().__init__();self.c=c
        self.bodies=nn.ModuleList([TangentNet(din,np.zeros(din+1),c) for _ in range(c['members'])])
        initial=math.log(c['initial_presence']/(1-c['initial_presence']))+c['temperature']*math.log(-c['stretch_low']/c['stretch_high'])
        self.alpha=nn.Parameter(torch.full((c['members'],22),initial),requires_grad=c['gate_mode']=='learned')
    def gates(self,uniform=None):
        c=self.c
        if c['gate_mode']=='open':return torch.ones_like(self.alpha)
        if uniform is None:return deterministic_gate(self.alpha,c['stretch_low'],c['stretch_high'])
        if uniform.shape!=self.alpha.shape:raise ValueError('One 22-field vector per independent member')
        return concrete_gate(self.alpha,uniform,c['temperature'],c['stretch_low'],c['stretch_high'])
    def forward(self,tx,uniform=None):
        g=self.gates(uniform)
        return torch.stack([body(apply_fields(tx,g[k]))[0] for k,body in enumerate(self.bodies)],dim=1)
    def diagnostics(self):
        with torch.no_grad():
            g=self.gates();p=presence_probability(self.alpha,self.c['temperature'],self.c['stretch_low'],self.c['stretch_high'])
            if self.c['gate_mode']=='open':p=torch.ones_like(p)
            masks=(g>0).float();union=(masks.sum(0)>0).sum();inter=(masks.sum(0)==len(g)).sum()
            return dict(member_active_fields=(g>0).sum(1).tolist(),member_fully_open_fields=(g==1).sum(1).tolist(),
                member_expected_fields=p.sum(1).tolist(),union_active_fields=int(union),intersection_active_fields=int(inter),
                deterministic_gates=g.tolist(),presence=p.tolist(),gate_locations=self.alpha.tolist(),
                member_gate_location_spread=float(self.alpha.std(0,unbiased=False).mean()),
                independent_encoder_parameters=True,no_ungated_input_bypass=True,nominal_gate_shared_across_category_block=True,
                no_shared_body_or_label_memory=True)

class EnsembleModel:
    def __init__(self,net,c,prep,center,scale,physical_scale,bootstrap_digest=None):
        self.net=net;self.config=c;self.prep=prep;self.center=center;self.scale=scale
        self.physical_scale=physical_scale;self.bootstrap_digest=bootstrap_digest
    def physical(self,t):return (self.center+self.scale*t.clamp(-8,8)).exp()
    def member_prediction(self,x):
        threads();self.net.eval();tx=self.prep.transform(x);values=[]
        with torch.no_grad():
            for k in range(0,len(tx),128):values.append(self.physical(self.net(torch.from_numpy(tx[k:k+128]))).numpy())
        return np.concatenate(values) if values else np.empty((0,self.config['members']))
    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2):raise ValueError('Matching Iron parent required')
        out=np.asarray(parent,float).copy();out[:,1]=self.member_prediction(x).mean(1);return out
    def diagnostics(self,x,y):
        pred=self.member_prediction(x);errs=pred-y[:,1,None]
        return dict(**self.net.diagnostics(),fit_member_Time_MAE=np.abs(errs).mean(0).tolist(),
            fit_ensemble_Time_MAE=float(np.abs(pred.mean(1)-y[:,1]).mean()),
            fit_member_output_spread=float(pred.std(1).mean()),
            fit_pair_absolute_error_correlation=np.corrcoef(errs.T).tolist() if np.min(errs.std(0))>1e-8 else None,
            fit_bootstrap_digest=self.bootstrap_digest,aggregation='arithmetic physical Time mean',
            bootstrap_reweights_official_fit_rows_only=True)
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,center=self.center,
            scale=self.scale,physical_scale=self.physical_scale,bootstrap_digest=self.bootstrap_digest),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        net=EnsembleNet(prep.output_dim,v['config']);net.load_state_dict(v['state'])
        return cls(net,v['config'],prep,v['center'],v['scale'],v['physical_scale'],v['bootstrap_digest'])

def bootstrap_weights(n,members,rng):
    # Multiplier/Poisson bootstrap: no new observations or synthetic targets.
    w=rng.poisson(1,size=(n,members)).astype(np.float32)
    for k in range(members):
        if not w[:,k].sum():w[rng.integers(n),k]=1
    return w

def objective(model,tx,truth,weights,uniform):
    c=model.config
    deterministic=model.physical(model.net(tx))
    stochastic=model.physical(model.net(tx,uniform))
    ensemble=(deterministic.mean(1)-truth).abs().mean()/model.physical_scale
    # Each member's denominator uses only weights of its current fit minibatch.
    # Empty minibatch member has zero member gradient; aggregate risk can train it.
    member=((stochastic-truth[:,None]).abs()*weights).sum(0)/weights.sum(0).clamp_min(1)
    member=member.mean()/model.physical_scale
    expected=presence_probability(model.net.alpha,c['temperature'],c['stretch_low'],c['stretch_high']).sum(1).mean()
    if c['gate_mode']=='open':expected=expected*0+22
    penalty=c['field_cost']*expected if c['gate_mode']=='learned' else expected*0
    loss=(ensemble if c['coupled'] else ensemble*0)+c['member_weight']*member+penalty
    return loss,dict(deterministic_ensemble_Time_L1=float(ensemble.detach()),bootstrap_member_Time_L1=float(member.detach()),
        ensemble_gradient_active=bool(c['coupled']),field_presence_cost=float(penalty.detach()),
        mean_expected_member_fields=float(expected.detach()),sampled_zero_fields=float((model.net.gates(uniform)==0).sum(1).float().mean()))

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR fixed refit required')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=epochs<=300 or c['gate_mode'] not in ['learned','open'] or c['backbone'] not in ['mlp','attention']:
        raise ValueError('Invalid finite gate/architecture budget')
    if not isinstance(c['coupled'],bool) or not 2<=c['members']<=8 or not 4<=c['width']<=512 or not 2<=c['latent']<=32:
        raise ValueError('Invalid independent ensemble budget')
    if not 4<=c['attention_width']<=64 or c['attention_width']%2 or not 1<=c['batch_size']<=512 or not 1<=c['patience']<=300:
        raise ValueError('Invalid network budget')
    if not 0<c['temperature']<=1 or not 0<c['initial_presence']<1 or not c['stretch_low']<0 or not c['stretch_high']>1:
        raise ValueError('Invalid concrete gate distribution')
    if not all(np.isfinite(c[k]) and c[k]>=0 for k in ['field_cost','weight_decay']) or not all(np.isfinite(c[k]) and c[k]>0 for k in ['lr','gate_lr','member_weight']):
        raise ValueError('Invalid finite physical risk')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<3 or x.shape!=(len(x),22) or y.shape!=(len(x),2) or parent.shape!=y.shape or query_x.shape!=(len(query_x),22) or query_parent.shape!=(len(query_x),2):
        raise ValueError('Wrong input/target/parent shapes')
    if not all(np.isfinite(v).all() for v in (x,y,parent,query_x,query_parent)) or (y<=0).any():raise ValueError('Finite positive fit targets required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,0)
    tx=torch.from_numpy(prep.transform(x));truth=torch.tensor(y[:,1],dtype=torch.float32)
    weights=bootstrap_weights(len(x),c['members'],rng)
    import hashlib
    digest=hashlib.sha256(weights.tobytes()).hexdigest()
    logy=np.log(y[:,1]);net=EnsembleNet(prep.output_dim,c)
    model=EnsembleModel(net,c,prep,float(np.median(logy)),max(float(logy.std()),1e-4),max(float(y[:,1].std()),1e-3),digest)
    tw=torch.from_numpy(weights)
    groups=[dict(params=net.bodies.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])]
    if c['gate_mode']=='learned':groups.append(dict(params=[net.alpha],lr=c['gate_lr'],weight_decay=0))
    opt=torch.optim.AdamW(groups)
    initial=model.diagnostics(x,y)
    curves=[dict(epoch=0,fit_Time_MAE=initial['fit_ensemble_Time_MAE'],ensemble_diagnostics=initial)]
    best=float('inf');state=None;best_epoch=0;stale=0
    if selection_y is not None:
        best=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean())
        curves[0]['selection_Time_MAE']=best;state=copy.deepcopy(net.state_dict())
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));stats=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']];u=torch.tensor(rng.random((c['members'],22)),dtype=torch.float32)
            opt.zero_grad();loss,stat=objective(model,tx[ix],truth[ix],tw[ix],u)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite ensemble physical risk')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();stats.append(stat)
            with torch.no_grad():net.alpha.clamp_(-12,12)
        row=dict(epoch=epoch,**{k:float(np.mean([s[k] for s in stats])) for k in stats[0]})
        if epoch==1 or epoch%10==0 or epoch==epochs:row['ensemble_diagnostics']=model.diagnostics(x,y)
        if selection_y is not None:
            value=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_Time_MAE']=value
            if value<best-1e-7:best=value;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    curves[-1]['chosen_checkpoint_ensemble_diagnostics']=model.diagnostics(x,y)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,'current_fit_only':True,
        'bootstrap_current_fit_only':True,'parent_Time_used':False,'parent_Iron_unchanged':True,
        'independent_gated_encoders_not_shared_weight_ensemble':True,'aggregation':'arithmetic physical Time mean',
        'deterministic_serving_ensemble_risk_and_stochastic_bootstrap_member_risk':True,
        'not_full_Dream_RSI_RRSI_or_full_paper_reproduction':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings=settings,curves=curves)
