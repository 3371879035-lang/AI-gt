"""TabM-inspired shared-weight ensemble and a joint-target PC extension.

The individual member losses are averaged during training. Predictions are
averaged only for selection/inference, following the authors' core mechanism.
"""
import numpy as np
import torch
from torch import nn
from model_common import TabularModel, fit_network


class EnsembleLinear(nn.Module):
    def __init__(self, din, dout, k, first=False):
        super().__init__(); self.shared=nn.Linear(din,dout,bias=False)
        self.r=nn.Parameter(torch.ones(k,din)); self.s=nn.Parameter(torch.ones(k,dout))
        self.bias=nn.Parameter(torch.zeros(k,dout))
        if first: nn.init.normal_(self.r,0.,1.)

    def forward(self,x): return self.shared(x*self.r[None])*self.s[None]+self.bias[None]


class EnsembleNet(nn.Module):
    def __init__(self, din, config):
        super().__init__(); self.config=config; k=int(config['members']); w=int(config['width'])
        self.k=k; self.blocks=nn.ModuleList([EnsembleLinear(din,w,k,True),EnsembleLinear(w,w,k)])
        self.dropout=nn.Dropout(float(config['dropout']))
        self.out_weight=nn.Parameter(torch.randn(k,w,2)*.03); self.out_bias=nn.Parameter(torch.zeros(k,2))
        self.use_pc=bool(config.get('use_pc',False))
        if self.use_pc:
            self.latent=nn.Linear(w,16)
            self.decoder=nn.Sequential(nn.Linear(16,w),nn.GELU(),nn.Linear(w,2))

    def forward(self,x,steps=None,training_graph=False):
        h=x[:,None,:].expand(-1,self.k,-1)
        for layer in self.blocks: h=self.dropout(torch.relu(layer(h)))
        t=torch.einsum('bkw,kwo->bko',h,self.out_weight)+self.out_bias
        if not self.use_pc: return t,{}
        a=torch.tanh(self.latent(h)); z=a; initial=t; energies=[]
        if not training_graph:
            a=a.detach(); z=z.detach().requires_grad_(True); t=t.detach().requires_grad_(True)
        def energy(): return .5*(z-a).square().mean(2)+(t-self.decoder(z)).square().mean(2)
        count=int(self.config['pc_steps'] if steps is None else steps)
        for _ in range(count):
            e=energy(); energies.append(e)
            gz,gt=torch.autograd.grad(e.sum(),(z,t),create_graph=training_graph)
            z=z-float(self.config['pc_lr'])*gz; t=t-float(self.config['pc_lr'])*gt
        energies.append(energy())
        return t,dict(initial=initial,energy=energies)


class EnsembleModel(TabularModel):
    network_class=EnsembleNet

    def predict_with_steps(self,x,parent=None,steps=None,diagnostics=False):
        from model_common import threads
        threads(); self.net.eval(); values=[]; energy=[]
        with torch.enable_grad():
            tx=self.prep.transform(x)
            for start in range(0,len(tx),128):
                p,trace=self.net(torch.from_numpy(tx[start:start+128]),steps=steps,training_graph=False)
                values.append(p.mean(1).detach().numpy())
                if trace: energy.append(np.stack([v.detach().numpy().mean(1) for v in trace['energy']],axis=1))
        pred=np.concatenate(values)*self.ys+self.yc
        if self.config.get('target_mode')=='parent_residual': pred=pred+parent
        return (pred,np.concatenate(energy).mean(0).tolist() if energy else []) if diagnostics else pred


DEFAULTS=dict(members=16,width=96,n_bins=8,dropout=.05,use_pc=False,pc_steps=3,pc_lr=.15,
              intermediate_weight=.2,energy_weight=.01,target_mode='direct',lr=.002,
              weight_decay=.0003,batch_size=128,max_epochs=300,patience=35)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,**kwargs):
    return fit_network(EnsembleModel,DEFAULTS,config,x,y,parent,query_x,query_parent,names,seed,**kwargs)
