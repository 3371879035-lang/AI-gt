"""FastKAN-inspired learned edge functions; no external weights or packages.

Fit-standardized fields, a linear path and RBF edge functions preserve input
amplitude. A composition control distinguishes new interactions from additive
shape fitting. Optional joint PC changes latent AND target states.
"""
import torch
from torch import nn
from model_common import TabularModel,fit_network


class EdgeLayer(nn.Module):
    def __init__(self,din,dout,grids=9):
        super().__init__();self.base=nn.Linear(din,dout)
        self.register_buffer('grid',torch.linspace(-3,3,grids))
        self.weight=nn.Parameter(torch.randn(dout,din,grids)*.025)
    def forward(self,x):
        rbf=torch.exp(-((x[:,:,None]-self.grid[None,None,:])/.75).square())
        return self.base(x)+torch.einsum('big,oig->bo',rbf,self.weight)


class EdgeNet(nn.Module):
    def __init__(self,din,config):
        super().__init__();self.config=config;self.composition=bool(config['composition'])
        self.use_pc=bool(config.get('use_pc',False));width=int(config['width'])
        self.first=EdgeLayer(din,width if self.composition else 2)
        if self.composition:self.second=EdgeLayer(width,2)
        if self.use_pc:
            if not self.composition:raise ValueError('PC requires the composed latent')
            self.decoder=EdgeLayer(width,2)
    def forward(self,x,steps=None,training_graph=False):
        if not self.composition:return self.first(x)[:,None,:],{}
        a=2*torch.tanh(self.first(x)/2);z=a;t=self.second(z);initial=t
        if not self.use_pc:return t[:,None,:],{}
        if not training_graph:a=a.detach();z=z.detach().requires_grad_(True);t=t.detach().requires_grad_(True)
        def energy():return .5*(z-a).square().mean(1)+(t-self.decoder(z)).square().mean(1)
        energies=[]
        for _ in range(int(self.config['pc_steps'] if steps is None else steps)):
            e=energy();energies.append(e)
            gz,gt=torch.autograd.grad(e.sum(),(z,t),create_graph=training_graph)
            z=z-float(self.config['pc_lr'])*gz;t=t-float(self.config['pc_lr'])*gt
        energies.append(energy())
        return t[:,None,:],dict(initial=initial[:,None,:],energy=energies)


class EdgeModel(TabularModel):
    network_class=EdgeNet


DEFAULTS=dict(composition=True,use_pc=False,width=12,n_bins=0,pc_steps=3,pc_lr=.15,intermediate_weight=.2,
              energy_weight=.01,target_mode='direct',lr=.002,weight_decay=.001,batch_size=128,max_epochs=300,patience=40)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,**kwargs):
    return fit_network(EdgeModel,DEFAULTS,config,x,y,parent,query_x,query_parent,names,seed,**kwargs)
