"""NODE-inspired trainable interaction partitions; architecture only.

Original CPU implementation: sparsemax routing instead of paper entmax,
sigmoid split probabilities instead of entmoid, learned leaf embeddings and
optional within-example Attention/explicit joint predictive coding. No context
labels, external data, pretrained weights or invented sample ordering.
"""
import math
import numpy as np
import torch
from torch import nn
from model_common import TabularModel, fit_network


def sparsemax(logits):
    z=logits-logits.max(-1,keepdim=True).values
    zs=torch.sort(z,dim=-1,descending=True).values
    k=torch.arange(1,z.shape[-1]+1,device=z.device,dtype=z.dtype)
    cumulative=zs.cumsum(-1)
    support=1+k*zs>cumulative
    size=support.sum(-1,keepdim=True)
    tau=(cumulative.gather(-1,size-1)-1)/size.to(z.dtype)
    return torch.clamp(z-tau,min=0)


class PartitionLayer(nn.Module):
    def __init__(self,din,trees,depth,channels,learn_routing):
        super().__init__()
        if not 1<=depth<=6:raise ValueError('Finite partition depth required')
        self.logits=nn.Parameter(torch.randn(trees,depth,din)*.15)
        with torch.no_grad():
            ix=torch.randint(din,(trees,depth,1))
            self.logits.scatter_add_(-1,ix,torch.ones_like(ix,dtype=torch.float32)*.6)
        self.threshold=nn.Parameter(torch.randn(trees,depth)*.3)
        self.log_temperature=nn.Parameter(torch.zeros(trees,depth))
        self.leaves=nn.Parameter(torch.randn(trees,2**depth,channels)*.15)
        codes=torch.arange(2**depth)[:,None]
        self.register_buffer('bits',((codes>>torch.arange(depth))&1).bool())
        if not learn_routing:
            for p in (self.logits,self.threshold,self.log_temperature):p.requires_grad_(False)
    def probabilities(self,x):
        value=torch.einsum('bi,tdi->btd',x,sparsemax(self.logits))
        temp=self.log_temperature.exp().clamp(.15,5.)
        right=torch.sigmoid((value-self.threshold)/temp)
        p=torch.where(self.bits[None,None],right[:,:,None],1-right[:,:,None]).prod(-1)
        return p
    def forward(self,x):
        p=self.probabilities(x)
        return torch.einsum('btl,tlc->btc',p,self.leaves)


class TokenBlock(nn.Module):
    # Explicit matmul implementation permits PC higher-order gradients on CPU.
    def __init__(self,width,heads):
        super().__init__();self.heads=heads;self.width=width
        self.norm1=nn.LayerNorm(width);self.qkv=nn.Linear(width,3*width)
        self.proj=nn.Linear(width,width);self.norm2=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
    def forward(self,x):
        b,n,d=x.shape;h=self.heads
        q,k,v=self.qkv(self.norm1(x)).reshape(b,n,3,h,d//h).permute(2,0,3,1,4)
        weights=(q@k.transpose(-1,-2)/math.sqrt(d//h)).softmax(-1)
        x=x+self.proj((weights@v).transpose(1,2).reshape(b,n,d))
        return x+self.ff(self.norm2(x))


class PartitionNet(nn.Module):
    def __init__(self,din,c):
        super().__init__();self.config=c;w=int(c['width']);n=int(c['trees']);ch=int(c['channels'])
        self.partitions=PartitionLayer(din,n,int(c['depth']),ch,bool(c['learn_routing']))
        self.attention=bool(c['use_attention']);self.use_pc=bool(c['use_pc'])
        if self.attention:
            self.token_map=nn.Linear(ch,w)
            self.ids=nn.Parameter(torch.randn(1,n+1,w)*.02)
            self.cls=nn.Parameter(torch.zeros(1,1,w))
            self.blocks=nn.ModuleList([TokenBlock(w,2) for _ in range(2)])
        else:self.latent_map=nn.Linear(n*ch,w)
        self.head=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,2))
        if self.use_pc:self.decoder=nn.Sequential(nn.Linear(w,w),nn.Tanh(),nn.Linear(w,2))
    def forward(self,x,steps=None,training_graph=False):
        tokens=self.partitions(x)
        if self.attention:
            h=torch.cat((self.cls.expand(len(x),-1,-1),self.token_map(tokens)),1)+self.ids
            for block in self.blocks:h=block(h)
            a=2*torch.tanh(h[:,0]/2)
        else:a=2*torch.tanh(self.latent_map(tokens.flatten(1))/2)
        z=a;t=self.head(z);initial=t
        if not self.use_pc:return t[:,None,:],{}
        if not training_graph:
            a=a.detach();z=z.detach().requires_grad_(True);t=t.detach().requires_grad_(True)
        def energy():return .5*(z-a).square().mean(1)+(t-self.decoder(z)).square().mean(1)
        trajectory=[]
        for _ in range(int(self.config['pc_steps'] if steps is None else steps)):
            e=energy();trajectory.append(e)
            gz,gt=torch.autograd.grad(e.sum(),(z,t),create_graph=training_graph)
            z=z-float(self.config['pc_lr'])*gz;t=t-float(self.config['pc_lr'])*gt
        trajectory.append(energy())
        return t[:,None,:],dict(initial=initial[:,None,:],energy=trajectory)


class PartitionModel(TabularModel):
    network_class=PartitionNet
    def predict_with_steps(self,x,parent=None,steps=3,diagnostics=False):
        p,traces=self.normalized(x,steps=steps,diagnostics=diagnostics)
        p=p*self.ys+self.yc
        if self.config['target_mode']=='parent_residual':
            if parent is None or np.asarray(parent).shape!=p.shape:raise ValueError('Matching parent required')
            p=p+parent
        trajectory=[]
        if traces and 'energy' in traces[0]:
            for k in range(len(traces[0]['energy'])):
                trajectory.append(float(torch.cat([t['energy'][k].detach() for t in traces]).mean()))
        return p,trajectory

DEFAULTS=dict(trees=32,depth=4,channels=8,width=32,n_bins=0,
              learn_routing=True,use_attention=False,use_pc=False,pc_steps=3,pc_lr=.15,
              intermediate_weight=.2,energy_weight=.01,target_mode='direct',
              lr=.003,weight_decay=.0001,batch_size=128,max_epochs=220,patience=30)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,**kwargs):
    c={**DEFAULTS,**config}
    if int(c['width'])%2:raise ValueError('Attention width must support two heads')
    return fit_network(PartitionModel,DEFAULTS,c,x,y,parent,query_x,query_parent,names,seed,**kwargs)
