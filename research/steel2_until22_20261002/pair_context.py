"""Nonself pair-supervised label relations, contrasted with pooled loss and joint PC.

This differs from a learned-distance weighted mean: the value network can
transfer a neighbor residual to a different query through feature relations.
No pretrained weights, invented order, query labels or query-to-query context.
"""
import numpy as np
import torch
from torch import nn
from model_common import TabularModel,threads
from pair_training import fit_network


class PairContextNet(nn.Module):
    def __init__(self,din,config):
        super().__init__();self.config=config;w=int(config['width'])
        self.encode=nn.Sequential(nn.Linear(din,w),nn.SiLU(),nn.Linear(w,w))
        self.diagonal=nn.Parameter(torch.zeros(din))
        self.log_temperature=nn.Parameter(torch.zeros(2))
        self.pair_value=nn.Sequential(nn.Linear(w+2,w),nn.SiLU(),nn.Linear(w,2))
        nn.init.zeros_(self.pair_value[-1].weight);nn.init.zeros_(self.pair_value[-1].bias)
        self.target_decoder=nn.Linear(2,w,bias=False)
        self.readout=nn.Sequential(nn.Linear(w,w),nn.Tanh(),nn.Linear(w,2))
        nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)
        self.encode.requires_grad_(not bool(config.get('freeze_encoder',True)))

    def forward(self,q,memory,memory_y,exclude=None,steps=None):
        if len(memory)<2:raise ValueError('At least two fit context rows')
        mask=None
        if exclude is not None:
            mask=(torch.arange(len(memory))[None,:]==exclude[:,None]) if exclude.ndim==1 else exclude
            if mask.all(1).any():raise ValueError('No non-self context')
        zq=self.encode(q);zm=self.encode(memory)
        scaled_q=q*torch.exp(self.diagonal.clamp(-3,3));scaled_m=memory*torch.exp(self.diagonal.clamp(-3,3))
        # Polynomial squared distance supports PC's second-order gradients;
        # torch.cdist's small-matrix CPU kernel does not implement them.
        def squared_distance(a,b):
            return (a.square().sum(1)[:,None]+b.square().sum(1)[None,:]-2*a@b.T).clamp_min(0)
        dist=squared_distance(scaled_q,scaled_m)/q.shape[1]+squared_distance(zq,zm)/zq.shape[1]
        if mask is not None:dist=dist.masked_fill(mask,float('inf'))
        k=min(int(self.config['neighbors']),len(memory)-(1 if mask is not None and mask.any() else 0))
        distance,indices=dist.topk(k,dim=1,largest=False)
        if not torch.isfinite(distance).all():raise FloatingPointError('Invalid neighborhood distance')
        values=memory_y[indices]
        if self.config.get('pair_values',True):
            pair=torch.cat((zq[:,None,:]-zm[indices],values),dim=-1)
            values=values+self.pair_value(pair)
        temp=torch.exp(self.log_temperature.clamp(-6,3))*float(self.config['temperature'])
        weights=torch.softmax(-distance[:,:,None]/temp[None,None,:],dim=1)
        initial=(weights*values).sum(1)
        count=int(self.config.get('pc_steps',0) if steps is None else steps)
        if not self.config.get('joint_pc',False):count=0
        if count==0:return initial,{'initial':initial,'energy':[],'target_movement':0.,'pair_predictions':values}
        # Separate state nodes from the initializer so partial derivatives do
        # not identify the optimized state with its fixed amortized prior.
        z=zq.clone();t=initial.clone();trajectory=[]
        with torch.enable_grad():
            if not z.requires_grad:z=z.detach().requires_grad_(True)
            if not t.requires_grad:t=t.detach().requires_grad_(True)
            for _ in range(count):
                decoded=zq+self.target_decoder(t)
                energy=(t-(initial+self.readout(z))).square().mean(1)+.1*(z-decoded).square().mean(1)
                trajectory.append(energy)
                dz,dt=torch.autograd.grad(energy.sum(),(z,t),create_graph=self.training)
                z=z-float(self.config['pc_lr'])*dz
                t=t-float(self.config['pc_lr'])*dt
            trajectory.append((t-(initial+self.readout(z))).square().mean(1)+.1*(z-zq-self.target_decoder(t)).square().mean(1))
        return t,{'initial':initial,'energy':trajectory,'target_movement':float((t-initial).detach().abs().mean()),'pair_predictions':values}


class RetrievalPairContextModel(TabularModel):
    network_class=PairContextNet

    def predict_with_steps(self,x,parent,steps=0,diagnostics=False):
        threads();self.net.eval();tx=self.prep.transform(x);out=[];traces=[]
        with torch.enable_grad():
            for start in range(0,len(tx),128):
                p,trace=self.net(torch.from_numpy(tx[start:start+128]),torch.from_numpy(self.memory_x),torch.from_numpy(self.memory_y),steps=steps)
                out.append(p.detach().numpy())
                if trace['energy']:traces.append([float(e.detach().mean()) for e in trace['energy']])
        result=np.concatenate(out)*self.ys+self.yc
        if self.config.get('target_mode')=='parent_residual':result=result+np.asarray(parent)
        energy=[] if not traces else np.mean(traces,axis=0).tolist()
        return (result,energy) if diagnostics else result


DEFAULTS=dict(width=48,n_bins=4,neighbors=32,temperature=.12,memory_fraction=.75,
              target_mode='parent_residual',pair_values=True,joint_pc=False,pc_steps=3,pc_lr=.25,
              freeze_encoder=True,pair_supervision=False,intermediate_weight=.25,energy_weight=.005,lr=.001,weight_decay=.001,batch_size=128,max_epochs=180,patience=25)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,**kwargs):
    return fit_network(RetrievalPairContextModel,DEFAULTS,config,x,y,parent,query_x,query_parent,names,seed,**kwargs)
