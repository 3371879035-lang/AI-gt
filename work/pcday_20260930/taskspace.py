"""G0-informed task residual state. Quadratic PC is explicitly a fusion control.
No raw-feature reconstruction; robust PC tests task-space discrepancy resolution.
Parameters are trained by backpropagation, not a claimed local PC learning rule.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from contracts import guard

def consensus(prior,proposals,weights,*,steps,robust):
    if not 0<=steps<=60:raise ValueError('Invalid steps')
    z=prior;curves=[];delta=.01
    def energy(state):
        e=state[:,None]-proposals
        data=delta**2*(torch.sqrt(1+(e/delta)**2)-1) if robust else .5*e**2
        return .5*(state-prior)**2+(weights*data).mean(1)
    curves.append(energy(z))
    for _ in range(steps):
        e=z[:,None]-proposals
        derivative=e/torch.sqrt(1+(e/delta)**2) if robust else e
        grad=z-prior+(weights*derivative).mean(1)
        z=torch.clamp(z-.25*grad,-.04,.04);curves.append(energy(z))
    return z,torch.stack(curves,1)

class TaskPC(nn.Module):
    def __init__(self,n_features,groups,*,attention=False,robust=False):
        super().__init__();self.groups=groups;self.robust=robust
        if sorted(j for g in groups for j in g)!=list(range(n_features)) or len(groups)!=4:raise ValueError('Invalid groups')
        def head(n):
            a=nn.Sequential(nn.Linear(n,8),nn.Tanh(),nn.Linear(8,1));nn.init.zeros_(a[-1].weight);nn.init.zeros_(a[-1].bias);return a
        self.prior=head(n_features+1);self.proposals=nn.ModuleList([head(len(g)+1) for g in groups])
        self.precision=nn.Sequential(nn.Linear(13,8),nn.Tanh(),nn.Linear(8,4)) if attention else None
        if self.precision is not None:nn.init.zeros_(self.precision[-1].weight);nn.init.zeros_(self.precision[-1].bias)
    def forward(self,x,parent,steps=5):
        b=torch.log(parent/100.)[:,None]
        prior=.04*torch.tanh(self.prior(torch.cat([x,b],1)).squeeze(1))
        proposals=torch.cat([.04*torch.tanh(h(torch.cat([x[:,g],b],1))) for g,h in zip(self.groups,self.proposals)],1)
        if self.precision is None:w=torch.ones_like(proposals)
        else:
            summary=torch.stack([v for g in self.groups for v in (x[:,g].mean(1),(x[:,g]**2).mean(1))],1)
            disagreement=(proposals-proposals.mean(1,keepdim=True))/.04
            w=.5+2*torch.softmax(self.precision(torch.cat([summary,b,disagreement],1)),1)
        z,e=consensus(prior,proposals,w,steps=steps,robust=self.robust)
        exact=(prior+(w*proposals).mean(1))/2 if not self.robust else None
        return z,dict(energy=e,weights=w,prior=prior,proposals=proposals,closed_form=exact)

def predict(model,x,parent,steps):
    model.eval()
    with torch.no_grad():
        corr,a=model(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(parent,dtype=torch.float32),steps)
    aux={k:None if v is None else v.numpy() for k,v in a.items()}
    out=np.asarray(parent,float)*np.exp(corr.numpy().astype(float))
    aux['correction']=corr.numpy();return out,aux

def fit_stage(x,y,parent,groups,config,seed,*,stop=None,epochs=None):
    torch.set_num_threads(1);torch.manual_seed(seed)
    center=x.mean(0);scale=np.maximum(x.std(0),1e-6)
    trans=lambda z:np.clip((z-center)/scale,-8,8).astype(np.float32)
    tx=torch.tensor(trans(x));tp=torch.tensor(parent,dtype=torch.float32);ty=torch.tensor(y,dtype=torch.float32)
    model=TaskPC(x.shape[1],groups,attention=config['attention'],robust=config['robust']);steps=config['steps']
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    curve=[];selected=0;best=float('inf');best_trained=None;last=0;rng=np.random.default_rng(seed)
    def measure(ep):
        pred,a=predict(model,tx.numpy(),parent,steps)
        r=dict(epoch=ep,train_wmape=float(np.abs(y-pred).sum()/np.abs(y).sum()),energy_before=float(a['energy'][:,0].mean()),energy_after=float(a['energy'][:,-1].mean()),correction_std=float(a['correction'].std()))
        if stop is not None:
            sx,sy,sp=stop;p,_=predict(model,trans(sx),sp,steps);r['inner_wmape']=float(np.abs(sy-p).sum()/np.abs(sy).sum())
        curve.append(r);return r
    first=measure(0);best=first.get('inner_wmape',best)
    limit=80 if epochs is None else int(epochs)
    for ep in range(1,limit+1):
        guard();model.train()
        for ix in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
            correction,a=model(tx[ix],tp[ix],steps)
            loss=torch.abs(tp[ix]*torch.exp(correction)-ty[ix]).mean()/float(np.mean(y))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite task loss')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if ep%5==0 or ep==limit:
            r=measure(ep)
            if stop is not None:
                if best_trained is None or r['inner_wmape']<best_trained['inner_wmape']:best_trained=dict(r)
                if r['inner_wmape']<best-1e-7:best=r['inner_wmape'];selected=ep;last=ep
                if ep>=20 and ep-last>=20:break
    return model,dict(center=center,scale=scale,selected_epochs=selected if stop is not None else limit,curve=curve,best_trained_diagnostic=best_trained,parameters=sum(p.numel() for p in model.parameters()))
