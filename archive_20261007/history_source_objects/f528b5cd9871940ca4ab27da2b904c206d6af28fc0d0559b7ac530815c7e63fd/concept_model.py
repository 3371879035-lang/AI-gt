"""Full-output contextual concepts; P/C/J are same-init matched loss controls."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('P','C','J')

def require(v,m):
    if not v: raise ValueError(m)

class ConceptModel(nn.Module):
    def __init__(self,statistics):
        super().__init__()
        require(set(statistics)=={'concept_mean','concept_scale','constant','units','initial_theta','initial_intercepts'},'Exact statistics')
        for n in statistics:
            v=torch.as_tensor(statistics[n],dtype=torch.bool if n=='constant' else torch.float64).clone()
            shape={'concept_mean':(27,),'concept_scale':(27,),'constant':(27,),
                   'units':(2,),'initial_theta':(2,27),'initial_intercepts':(2,)}[n]
            require(tuple(v.shape)==shape,'Statistic shape '+n)
            if n!='constant':require(bool(torch.isfinite(v).all()),'Finite statistics')
            if n in ('units','concept_scale'):require(bool((v>0).all()),'Positive statistics')
            self.register_buffer(n,v)
        self.encoder=nn.Sequential(nn.Linear(29,128),nn.LayerNorm(128),nn.ReLU(),
                                  nn.Linear(128,128),nn.LayerNorm(128),nn.ReLU(),
                                  nn.Linear(128,32),nn.LayerNorm(32))
        self.coefficient_head=nn.Linear(32,54)
        nn.init.zeros_(self.coefficient_head.weight);nn.init.zeros_(self.coefficient_head.bias)
        self.category_intercepts=nn.Parameter(torch.zeros(2,2))

    def chart(self,concepts,category,input_grad=False):
        require(concepts.ndim==2 and concepts.shape[1]==27 and bool(torch.isfinite(concepts).all()),'27 finite concepts')
        require(category.shape==(len(concepts),) and bool(((category==0)|(category==1)).all()),'Category0/1')
        h=((concepts.double()-self.concept_mean)/self.concept_scale).detach().requires_grad_(input_grad)
        return h,category.long().detach()

    def components(self,h,category):
        one=F.one_hot(category,2).to(dtype=torch.float32)
        residual=self.coefficient_head(self.encoder(torch.cat([h.float(),one],1))).reshape(-1,2,27)
        theta=self.initial_theta[None]+residual.double()*(~self.constant)[None,None,:]
        g=(theta*h[:,None,:]).sum(2)+self.initial_intercepts+self.category_intercepts[:,category].T.double()
        # g[:,0] is latent log-Iron; g[:,1] is log-Time. Derivatives are concepts, not physical inputs.
        physical_log=torch.stack([g[:,0]+.35*g[:,1],g[:,1]],1)
        log_ratio=physical_log-self.units.log()
        pred=log_ratio.clamp(-6.,6.).exp()*self.units
        return pred,g,theta,log_ratio

    def forward(self,concepts,category):
        h,c=self.chart(concepts,category)
        return self.components(h,c)[0]

    def statistics(self):
        return {k:getattr(self,k) for k in ('concept_mean','concept_scale','constant','units','initial_theta','initial_intercepts')}

def penalties(h,g,theta,create_graph=True):
    require(h.requires_grad and theta.shape==(len(h),2,27) and g.shape==(len(h),2),'Derivative shapes')
    jac=torch.stack([torch.autograd.grad(g[:,t].sum(),h,create_graph=create_graph,retain_graph=True)[0] for t in range(2)],1)
    return (jac-theta).square().mean(),jac.square().mean(),jac

def objective(arm,pred,targets,units,matching,zero):
    require(arm in ARMS,'Fixed arm')
    require(targets.shape==pred.shape and bool(torch.isfinite(targets).all() and (targets>0).all()),'Positive finite FIT targets')
    mae=((pred.double()-targets.double()).abs()/units).mean()
    return mae+(matching if arm=='C' else zero if arm=='J' else 0),mae
