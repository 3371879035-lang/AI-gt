import torch
from torch import nn
from factor_model import FactorNet

class SensitivityNet(nn.Module):
    def __init__(self,g):
        super().__init__();self.g=dict(g)
        self.encoder=FactorNet(dict(family='factor_attention' if g['family']=='table_attention' else 'factor_product',pc=g['pc']),32)
        self.qkey=nn.Linear(16,16,bias=False);self.mkey=nn.Linear(16,16,bias=False)
        self.label_value=nn.Linear(1,16,bias=False);self.context_head=nn.Linear(16,1,bias=False)
        nn.init.zeros_(self.context_head.weight)
        self.metric=nn.Parameter(torch.zeros(22));self.posterior_basis=nn.Linear(16,8,bias=False)
    def forward(self,q,s,r,training=False,rng=None,sensitivity=None):
        n,k,d=s.shape
        qm=q*(torch.rand(q.shape,generator=rng)>.15).float() if training else None
        flat=s.reshape(-1,d);sm=flat*(torch.rand(flat.shape,generator=rng)>.15).float() if training else None
        prior,h,_,z=self.encoder.infer(q,training,qm)
        mp,mh,_,mz=self.encoder.infer(flat,training,sm);mp=mp.reshape(n,k);mz=mz.reshape(n,k,16)
        diff=s[:,:,:22]-q[:,None,:22]
        weight=self.metric.softmax(0)[None,None,:]
        if sensitivity is not None:
            weight=weight*sensitivity;weight=weight/weight.sum(2,keepdim=True).clamp_min(1e-8)
        distance=(diff.square()*weight).sum(2)
        logits=-distance+(self.qkey(z)[:,None,:]*self.mkey(mz)).sum(2)/4
        w=logits.softmax(1);innovation=r-mp
        if self.g['family']=='local_posterior':
            basis=self.posterior_basis(mz-z[:,None,:]);phi=torch.cat([torch.ones_like(basis[:,:,:1]),basis],2)
            precision=torch.einsum('nk,nki,nkj->nij',w,phi,phi)+torch.diag(torch.tensor([.01]+[.1]*8,device=q.device,dtype=q.dtype))[None]
            rhs=torch.einsum('nk,nki,nk->ni',w,phi,innovation)
            coefficients=torch.linalg.solve(precision,rhs[:,:,None])[:,:,0]
            change=coefficients[:,0]
        else:
            value=mz+self.label_value(innovation[:,:,None]);context=(value*w[:,:,None]).sum(1)
            change=(w*innovation).sum(1)+self.context_head(context)[:,0]
        prediction=prior+change
        rec=((self.encoder.decoder(h)-q).square().mean()+(self.encoder.decoder(mh)-flat).square().mean())/2 if self.g['pc'] else prediction.sum()*0
        movement=(z-h).square().mean().sqrt()
        entropy=-(w*w.clamp_min(1e-8).log()).sum(1).mean()
        return prediction,rec,movement,entropy,change.std(unbiased=False)

