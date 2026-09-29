"""Task-trained hybrid PC inference. This is not local Hebbian PC training.

Test inference updates per-sample latent states only. Input and parameter values
stay fixed. Attention controls bounded error precision, not QK output routing.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

class PCModel(nn.Module):
    def __init__(self,features,groups,attention=False,steps=5,latent=8,energy_weight=.001):
        super().__init__()
        self.groups=[list(g) for g in groups];self.steps=int(steps);self.energy_weight=float(energy_weight)
        flat=[j for g in groups for j in g]
        if sorted(flat)!=list(range(features)) or len(groups)!=4:raise ValueError('Four disjoint exhaustive groups required')
        self.enc1=nn.Sequential(nn.Linear(features,16),nn.Tanh(),nn.Linear(16,latent))
        self.enc2=nn.Sequential(nn.Linear(latent,4),nn.Tanh())
        self.dec1=nn.Sequential(nn.Linear(latent,16),nn.Tanh(),nn.Linear(16,features))
        self.dec2=nn.Linear(4,latent)
        self.head=nn.Linear(latent+4,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.precision=nn.Sequential(nn.Linear(8,8),nn.Tanh(),nn.Linear(8,4)) if attention else None
        if self.precision is not None:
            nn.init.zeros_(self.precision[-1].weight);nn.init.zeros_(self.precision[-1].bias)
    def weights(self,x):
        if self.precision is None:return torch.ones((len(x),4),dtype=x.dtype,device=x.device)
        # Observed, standardized group summaries. No labels or test-set statistics.
        stats=torch.stack([f(x[:,g]) for g in self.groups for f in (lambda a:a.mean(1),lambda a:(a*a).mean(1))],1)
        return .5+2.*torch.softmax(self.precision(stats),dim=1)
    def energy(self,x,z1,z2,prior,w):
        error=x-self.dec1(z1)
        group=torch.stack([(error[:,g]**2).mean(1) for g in self.groups],1)
        return .5*(w*group).mean(1)+.5*((z1-self.dec2(z2))**2).mean(1)+.05*((z2-prior)**2).mean(1)-.05*w.log().mean(1)
    def state_energy(self,x,state,prior,w):
        return self.energy(x,state[:,:-4],state[:,-4:],prior,w)
    def forward(self,x,parent,steps=None):
        k=self.steps if steps is None else int(steps)
        if k<0 or k>10:raise ValueError('Invalid inference budget')
        with torch.enable_grad():
            z1=self.enc1(x);z2=self.enc2(z1);prior=z2.detach()
            state=torch.cat([z1,z2],1)
            if not state.requires_grad:state.requires_grad_(True)
            w=self.weights(x);energy=self.state_energy(x,state,prior,w);path=[energy]
            for _ in range(k):
                grad=torch.autograd.grad(energy.sum(),state,create_graph=self.training,retain_graph=True)[0]
                # One coordinate vector makes latent partial derivatives exact.
                chosen=state;best=energy
                for power in range(5):
                    proposal=state-.25*(.5**power)*grad
                    ee=self.state_energy(x,proposal,prior,w);take=(ee<best)[:,None]
                    chosen=torch.where(take,proposal,chosen);best=torch.minimum(best,ee)
                state=chosen;energy=self.state_energy(x,state,prior,w);path.append(energy)
            z1,z2=state[:,:-4],state[:,-4:]
            correction=.04*torch.tanh(self.head(torch.cat([z1,z2],1)).squeeze(1))
            pred=parent*torch.exp(correction)
            return pred,dict(energy_path=torch.stack(path,1),weights=w,log_correction=correction)

def infer(model,x,parent,steps=None):
    model.eval()
    p,a=model(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(parent,dtype=torch.float32),steps)
    aux={k:v.detach().numpy() for k,v in a.items()}
    pred=np.asarray(parent,dtype=float)*np.exp(aux['log_correction'].astype(float))
    return pred,aux

def train_stage(x,y,parent,groups,config,seed,stop=None,epochs=None):
    """Only training and inner-stop labels accepted; outer labels never enter."""
    torch.set_num_threads(1);torch.manual_seed(seed)
    center=x.mean(0);scale=np.maximum(x.std(0),1e-6)
    transform=lambda a:np.clip((a-center)/scale,-8,8).astype(np.float32)
    tx=torch.tensor(transform(x));tp=torch.tensor(parent,dtype=torch.float32);ty=torch.tensor(y,dtype=torch.float32)
    den=float(np.mean(y));model=PCModel(x.shape[1],groups,**config)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(seed);curve=[];selected=0;last=0
    def evaluate(ep):
        pred,aux=infer(model,tx.numpy(),parent)
        row=dict(epoch=ep,train_wmape=float(np.abs(pred-y).sum()/np.abs(y).sum()),energy_before=float(aux['energy_path'][:,0].mean()),energy_after=float(aux['energy_path'][:,-1].mean()),correction_std=float(aux['log_correction'].std()))
        if stop is not None:
            sx,sy,sp=stop;q,b=infer(model,transform(sx),sp)
            row.update(inner_wmape=float(np.abs(q-sy).sum()/np.abs(sy).sum()),inner_energy_before=float(b['energy_path'][:,0].mean()),inner_energy_after=float(b['energy_path'][:,-1].mean()))
        curve.append(row);return row
    first=evaluate(0);best=first.get('inner_wmape',float('inf'))
    total=80 if epochs is None else int(epochs)
    for ep in range(1,total+1):
        model.train()
        for ix in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
            pred,aux=model(tx[ix],tp[ix])
            loss=torch.abs(pred-ty[ix]).mean()/den+model.energy_weight*aux['energy_path'][:,-1].mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if ep%5==0 or ep==total:
            row=evaluate(ep)
            if stop is not None and row['inner_wmape']<best-1e-7:best=row['inner_wmape'];selected=ep;last=ep
            if stop is not None and ep>=20 and ep-last>=20:break
    model.eval()
    return model,dict(center=center,scale=scale,selected_epochs=selected if stop is not None else total,curve=curve,parameters=sum(p.numel() for p in model.parameters()))
