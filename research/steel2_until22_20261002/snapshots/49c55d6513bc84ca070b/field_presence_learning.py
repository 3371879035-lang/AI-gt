"""Fit-only neural field selection via a custom hard-concrete physical risk.

Architecture idea: Louizos et al., ICLR2018, arxiv.org/abs/1712.01312.
Independent implementation: 22 field gates, one shared gate for the entire
nominal onehot block, current-fit log-median origin, positive physical TimeL1.
No external code execution, datasets, weights, RL, or full-paper claim.
"""
import copy,math
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor,threads
from tangent_specialization import TangentNet

DEFAULTS=dict(backbone='mlp',gate_mode='learned',width=256,latent=16,
    attention_width=32,temperature=2/3,stretch_low=-.1,stretch_high=1.1,
    initial_presence=.95,field_cost=.003,lr=.001,gate_lr=.01,
    weight_decay=.001,batch_size=128,max_epochs=220,patience=30)

def concrete_gate(alpha,uniform,beta=2/3,low=-.1,high=1.1):
    u=uniform.clamp(1e-6,1-1e-6)
    return (torch.sigmoid((torch.log(u)-torch.log1p(-u)+alpha)/beta)*(high-low)+low).clamp(0,1)

def presence_probability(alpha,beta=2/3,low=-.1,high=1.1):
    return torch.sigmoid(alpha-beta*math.log(-low/high))

def deterministic_gate(alpha,low=-.1,high=1.1):
    # Paper Eq13 estimator. It is not the expectation or a probability.
    return (torch.sigmoid(alpha)*(high-low)+low).clamp(0,1)

def apply_fields(tx,gates):
    if tx.ndim!=2 or tx.shape[1]<23 or gates.shape!=(22,):raise ValueError('22 whole-field gates required')
    return torch.cat([tx[:,:21]*gates[:21],tx[:,21:]*gates[21]],dim=1)

class FieldNet(nn.Module):
    def __init__(self,din,c):
        super().__init__();self.c=c
        # No ungated ridge bypass can silently preserve a removed input.
        self.body=TangentNet(din,np.zeros(din+1),c)
        initial=math.log(c['initial_presence']/(1-c['initial_presence']))+c['temperature']*math.log(-c['stretch_low']/c['stretch_high'])
        self.alpha=nn.Parameter(torch.full((22,),initial),requires_grad=c['gate_mode']=='learned')
    def gates(self,uniform=None):
        c=self.c
        if c['gate_mode']=='open':return torch.ones_like(self.alpha)
        if uniform is None:return deterministic_gate(self.alpha,c['stretch_low'],c['stretch_high'])
        return concrete_gate(self.alpha,uniform,c['temperature'],c['stretch_low'],c['stretch_high'])
    def forward(self,tx,uniform=None):
        t,_=self.body(apply_fields(tx,self.gates(uniform)));return t
    def diagnostics(self):
        with torch.no_grad():
            p=presence_probability(self.alpha,self.c['temperature'],self.c['stretch_low'],self.c['stretch_high'])
            if self.c['gate_mode']=='open':p=torch.ones_like(p)
            g=self.gates()
            return dict(expected_active_fields=float(p.sum()),deterministic_active_fields=int((g>0).sum()),
                deterministic_fully_open_fields=int((g==1).sum()),presence=p.tolist(),
                deterministic_gate=g.tolist(),gate_location=self.alpha.tolist(),
                presence_is_not_deterministic_gate=True,nominal_block_has_one_shared_gate=True,
                no_ungated_input_bypass=True,field_mode=self.c['gate_mode'])

class FieldModel:
    def __init__(self,net,c,prep,center,scale,physical_scale):
        self.net=net;self.config=c;self.prep=prep;self.center=center;self.scale=scale;self.physical_scale=physical_scale
    def physical(self,t):return (self.center+self.scale*t.clamp(-8,8)).exp()
    def predict(self,x,parent=None):
        threads();self.net.eval();tx=self.prep.transform(x);values=[]
        if parent is None or np.asarray(parent).shape!=(len(tx),2):raise ValueError('Matching Iron parent required')
        with torch.no_grad():
            for k in range(0,len(tx),128):values.append(self.physical(self.net(torch.from_numpy(tx[k:k+128]))).numpy())
        out=np.asarray(parent,float).copy();out[:,1]=np.concatenate(values) if values else np.empty(0)
        return out
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,
            center=self.center,scale=self.scale,physical_scale=self.physical_scale),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        net=FieldNet(prep.output_dim,v['config']);net.load_state_dict(v['state'])
        return cls(net,v['config'],prep,v['center'],v['scale'],v['physical_scale'])

def objective(model,tx,truth,uniform):
    c=model.config;t=model.net(tx,uniform)
    risk=(model.physical(t)-truth).abs().mean()/model.physical_scale
    expected=presence_probability(model.net.alpha,c['temperature'],c['stretch_low'],c['stretch_high']).sum()
    if c['gate_mode']=='open':expected=expected*0+22
    penalty=c['field_cost']*expected if c['gate_mode']=='learned' else expected*0
    return risk+penalty,dict(physical_Time_L1=float(risk.detach()),field_presence_cost=float(penalty.detach()),
        expected_active_fields=float(expected.detach()),sampled_zero_fields=int((model.net.gates(uniform)==0).sum()))

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR frozen refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=epochs<=300 or c['gate_mode'] not in ['learned','frozen','open'] or c['backbone'] not in ['mlp','attention']:
        raise ValueError('Invalid finite gate/architecture budget')
    if not 0<c['initial_presence']<1 or not 0<c['temperature']<=1 or not c['stretch_low']<0 or not c['stretch_high']>1:
        raise ValueError('Invalid hard concrete distribution')
    if not all(np.isfinite(c[k]) and c[k]>=0 for k in ['field_cost','weight_decay']) or not all(np.isfinite(c[k]) and c[k]>0 for k in ['lr','gate_lr']):
        raise ValueError('Invalid finite optimization risk')
    if not 1<=c['batch_size']<=1024 or not 1<=c['patience']<=300 or not 2<=c['latent']<=32 or c['attention_width']%2:
        raise ValueError('Invalid network budget')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<3 or x.shape!=(len(x),22) or y.shape!=(len(x),2) or parent.shape!=y.shape or query_x.shape!=(len(query_x),22) or query_parent.shape!=(len(query_x),2):
        raise ValueError('Wrong input/target/parent shape')
    if not all(np.isfinite(v).all() for v in [x,y,parent,query_x,query_parent]) or (y<=0).any():raise ValueError('Finite positive fit targets required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,0)
    tx=torch.from_numpy(prep.transform(x));truth=torch.tensor(y[:,1],dtype=torch.float32)
    logy=np.log(y[:,1]);model=FieldModel(FieldNet(prep.output_dim,c),c,prep,
        float(np.median(logy)),max(float(logy.std()),1e-4),max(float(y[:,1].std()),1e-3))
    net=model.net
    groups=[dict(params=net.body.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])]
    if c['gate_mode']=='learned':groups.append(dict(params=[net.alpha],lr=c['gate_lr'],weight_decay=0))
    opt=torch.optim.AdamW(groups)
    curves=[dict(epoch=0,fit_Time_MAE=float(abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),gate_diagnostics=net.diagnostics())]
    best=float('inf');state=None;best_epoch=0;stale=0
    if selection_y is not None:
        best=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean())
        curves[0]['selection_Time_MAE']=best;state=copy.deepcopy(net.state_dict())
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));stats=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']]
            # Same minibatches and uniform draws in all matching controls.
            u=torch.tensor(rng.random(22),dtype=torch.float32)
            opt.zero_grad();loss,stat=objective(model,tx[ix],truth[ix],u)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite field risk')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();stats.append(stat)
            with torch.no_grad():net.alpha.clamp_(-12,12)
        row=dict(epoch=epoch,**{k:float(np.mean([s[k] for s in stats])) for k in stats[0]})
        if epoch==1 or epoch%10==0 or epoch==epochs:row['gate_diagnostics']=net.diagnostics()
        if selection_y is not None:
            value=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_Time_MAE']=value
            if value<best-1e-7:best=value;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    curves[-1]['chosen_checkpoint_gate_diagnostics']=net.diagnostics()
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,
        'current_fit_only':True,'parent_Time_used':False,'parent_Iron_unchanged':True,
        'no_ungated_trend_or_label_memory':True,'learned_whole_field_structure_not_fixed_MI_selection':True,
        'custom_field_L0_risk_not_full_paper_reproduction':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings=settings,curves=curves)
