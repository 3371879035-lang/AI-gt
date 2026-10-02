"""Custom physical-Time regression with TANGOS-inspired latent attributions.

Idea only: Jeffares et al., ICLR 2023, arxiv.org/abs/2303.05506 and
github.com/alanjeffares/TANGOS. This is independently written for this task:
fit-local log trend, positive physical-L1 risk, numeric-only latent Jacobians,
bounded fit subsampling and optional field Attention. No downloaded code, data,
weights, pretraining or full paper benchmark/reproduction claim.
"""
import copy
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor,threads
from partition_attention import TokenBlock

DEFAULTS=dict(backbone='mlp',regularize=True,latent=16,width=256,
    attention_width=32,specialization_weight=.01,orthogonality_weight=.02,
    attribution_rows=32,attribution_units=8,lr=.001,weight_decay=.001,
    batch_size=128,max_epochs=220,patience=30)


def attribution_penalties(jac):
    """Per-fit-row [latent units,numeric fields] Jacobians; no cat derivative."""
    if jac.ndim!=3 or jac.shape[1]<2:raise ValueError('Need multiple latent units')
    specialization=jac.abs().sum(-1).mean()
    # A positive norm floor avoids sqrt(0)'s infinite backward derivative.
    unit=jac/(jac.square().sum(-1,keepdim=True)+1e-16).sqrt()
    cosine=(unit@unit.transpose(1,2)).abs()
    lower=torch.tril(torch.ones(cosine.shape[1:],dtype=torch.bool,device=jac.device),diagonal=-1)
    orthogonality=cosine[:,lower].mean()
    return specialization,orthogonality


def hidden_jacobians(hidden,inputs,units,rows,create_graph=True):
    # Every network operation is within one example; the summed derivative is
    # therefore the exact per-example latent Jacobian, not a batch average.
    return torch.stack([torch.autograd.grad(hidden[:rows,k].sum(),inputs,
        create_graph=create_graph,retain_graph=True)[0][:rows,:21] for k in units],1)


class TangentNet(nn.Module):
    def __init__(self,din,trend,c):
        super().__init__();self.c=c;d=int(c['latent']);w=int(c['width'])
        self.register_buffer('trend',torch.tensor(trend,dtype=torch.float32))
        if c['backbone']=='mlp':
            self.body=nn.Sequential(nn.Linear(din,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU());out=w
        elif c['backbone']=='attention':
            aw=int(c['attention_width']);self.maps=nn.ModuleList([nn.Linear(1,aw) for _ in range(21)])
            self.cat=nn.Linear(din-21,aw);self.ids=nn.Parameter(torch.randn(1,23,aw)*.02)
            self.cls=nn.Parameter(torch.zeros(1,1,aw));self.blocks=nn.ModuleList([TokenBlock(aw,2) for _ in range(2)])
            self.norm=nn.LayerNorm(aw);out=aw
        else:raise ValueError('Unknown tangent encoder')
        self.latent=nn.Linear(out,d);self.head=nn.Linear(d,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def encode(self,x):
        if self.c['backbone']=='mlp':h=self.body(x)
        else:
            tokens=torch.stack([m(x[:,i:i+1]) for i,m in enumerate(self.maps)]+[self.cat(x[:,21:])],1)
            tokens=torch.cat([self.cls.expand(len(x),-1,-1),tokens],1)+self.ids
            for b in self.blocks:tokens=b(tokens)
            h=self.norm(tokens[:,0])
        return torch.tanh(self.latent(h))
    def forward(self,x):
        h=self.encode(x);t=self.trend[0]+x@self.trend[1:]+self.head(h)[:,0]
        return t,h


class TangentModel:
    def __init__(self,net,c,prep,trend,center,scale,physical_scale):
        self.net=net;self.config=c;self.prep=prep;self.trend=trend
        self.center=center;self.scale=scale;self.physical_scale=physical_scale
    def physical(self,t):return (self.center+self.scale*t.clamp(-8,8)).exp()
    def predict(self,x,parent=None):
        threads();self.net.eval();tx=self.prep.transform(x);out=[]
        if parent is None or np.asarray(parent).shape!=(len(tx),2):raise ValueError('Matching Iron parent required')
        with torch.no_grad():
            for start in range(0,len(tx),128):
                t,h=self.net(torch.from_numpy(tx[start:start+128]));out.append(self.physical(t).numpy())
        pred=np.asarray(parent,float).copy();pred[:,1]=np.concatenate(out) if out else np.empty(0)
        return pred
    def diagnostics(self,x):
        self.net.eval();tx=torch.from_numpy(self.prep.transform(x[:32])).requires_grad_(True)
        with torch.enable_grad():
            h=self.net.encode(tx);jac=hidden_jacobians(h,tx,range(self.config['latent']),len(tx),False)
            spec,orth=attribution_penalties(jac)
            mass=jac.abs().sum(-1).clamp_min(1e-8)
            top3=jac.abs().topk(3,dim=-1).values.sum(-1)/mass
            return dict(latent_numeric_gradient_L1=float(spec.detach()),
                latent_pair_absolute_cosine=float(orth.detach()),
                latent_gradient_L2=float(jac.square().sum(-1).sqrt().mean().detach()),
                attribution_top3_fraction=float(top3.mean().detach()),
                head_weight_L2=float(self.net.head.weight.norm().detach()),
                numerical_fields=21,nominal_category_differentiated=False,
                zero_head_is_current_fit_trend_not_champion=True)
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,trend=self.trend,
            center=self.center,scale=self.scale,physical_scale=self.physical_scale),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        net=TangentNet(prep.output_dim,v['trend'],v['config']);net.load_state_dict(v['state'])
        return cls(net,v['config'],prep,v['trend'],v['center'],v['scale'],v['physical_scale'])


def fit_objective(model,tx,truth,units):
    tx=tx.detach().requires_grad_(True);t,h=model.net(tx)
    risk=(model.physical(t)-truth).abs().mean()/model.physical_scale
    rows=min(len(tx),int(model.config['attribution_rows']))
    jac=hidden_jacobians(h,tx,units,rows,True);spec,orth=attribution_penalties(jac)
    penalty=model.config['specialization_weight']*spec+model.config['orthogonality_weight']*orth
    loss=risk+(penalty if model.config['regularize'] else penalty*0)
    return loss,dict(physical_Time_L1=float(risk.detach()),
        numeric_latent_gradient_L1=float(spec.detach()),
        numeric_latent_pair_absolute_cosine=float(orth.detach()),
        gradient_penalty_in_objective=float(penalty.detach()) if model.config['regularize'] else 0,
        fit_attribution_rows=rows,fit_attribution_units=len(units))


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR frozen refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=epochs<=300 or not 2<=c['attribution_units']<=c['latent']<=21 or not 1<=c['attribution_rows']<=128:
        raise ValueError('Invalid finite attribution budget')
    if c['backbone'] not in ('mlp','attention') or c['attention_width']%2:
        raise ValueError('Invalid architecture')
    if min(c['specialization_weight'],c['orthogonality_weight'])<0:raise ValueError('Negative gradient penalty')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<3 or x.shape!=(len(x),22) or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):
        raise ValueError('Wrong input/target/parent shape')
    if not all(np.isfinite(v).all() for v in (x,y,parent,query_x,query_parent)) or (y<=0).any():raise ValueError('Finite positive fit targets required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,0)
    tx=torch.from_numpy(prep.transform(x));truth=torch.tensor(y[:,1],dtype=torch.float32)
    logy=np.log(y[:,1]);center=float(np.median(logy));scale=max(float(logy.std()),1e-4)
    a=np.c_[np.ones(len(x)),tx.numpy()].astype(float);reg=np.eye(a.shape[1])*.5;reg[0,0]=1e-8
    trend=np.linalg.solve(a.T@a+reg,a.T@((logy-center)/scale))
    net=TangentNet(prep.output_dim,trend,c)
    model=TangentModel(net,c,prep,trend,center,scale,max(float(y[:,1].std()),1e-3))
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    curves=[dict(epoch=0,fit_Time_MAE=float(abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),
        fit_attribution=model.diagnostics(x))]
    best=float('inf');state=None;best_epoch=0;stale=0
    if selection_y is not None:
        best=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean())
        curves[0]['selection_Time_MAE']=best;state=copy.deepcopy(net.state_dict())
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));stats=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']]
            # Controls consume the same unit-subsampling draws and fit batches.
            units=rng.choice(c['latent'],c['attribution_units'],replace=False).tolist()
            opt.zero_grad();loss,stat=fit_objective(model,tx[ix],truth[ix],units)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite tangent risk')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();stats.append(stat)
        row=dict(epoch=epoch,**{k:float(np.mean([s[k] for s in stats])) for k in stats[0]})
        if epoch==1 or epoch%10==0 or epoch==epochs:row['fit_attribution']=model.diagnostics(x)
        if selection_y is not None:
            value=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_Time_MAE']=value
            if value<best-1e-7:best=value;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    curves[-1]['chosen_checkpoint_fit_attribution']=model.diagnostics(x)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,
        'current_fit_only':True,'parent_Time_used':False,'parent_Iron_unchanged':True,
        'no_corrupted_inputs_or_reconstruction_objective':True,
        'latent_Jacobian_penalty_not_AGOP_input_metric':True,
        'custom_TANGOS_inspired_risk_not_full_paper_reproduction':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings=settings,curves=curves)
