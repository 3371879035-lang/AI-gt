"""Codex structural hypothesis: independent functions instead of shared heads."""
import numpy as np
import torch
from torch import nn
import architecture
OriginalNet=architecture.Net

class IndependentNet(OriginalNet):
    def __init__(self,d,g):
        super().__init__(d,g)
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d+1,24),nn.GELU(),nn.Linear(24,24),nn.GELU(),nn.Linear(24,1)) for _ in range(8)])
        # Deterministic feature subsets; identifiers and query labels are absent.
        masks=np.ones((8,d),dtype=np.float32)
        for i in range(6):masks[i,np.arange(d)%3==i%3]=0
        self.register_buffer('feature_masks',torch.tensor(masks))
        for e in self.experts:nn.init.zeros_(e[-1].bias);nn.init.normal_(e[-1].weight,std=.01)
    def forward(self,x,anchor):
        shared,_,recon,h=super().forward(x,anchor)
        functions=torch.cat([e(torch.cat([x*self.feature_masks[i],anchor[:,None]],1)) for i,e in enumerate(self.experts)],1)
        return .5*shared+.5*functions.mean(1),functions,recon,h

def activate():architecture.Net=IndependentNet
