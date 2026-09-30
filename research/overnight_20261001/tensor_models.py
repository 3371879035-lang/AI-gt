"""Distinct-feature third-order factorization, with additive control.

Newton identities form sums over i<j<k exactly: repeated-feature powers are
removed. This represents three-way feature interactions with a low-rank factor
shared over samples; it is neither a deeper MLP nor a pool-weight/seed search.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn
from density_models import ConditionalDensity,metric

class FactorNet(nn.Module):
    def __init__(self,n,config):
        super().__init__();self.config=dict(config);self.rank=int(config.get('rank',6));self.degree=int(config.get('degree',3))
        if self.degree not in (1,3):raise ValueError('Compare third-order with additive control, not new parameter sweeps')
        self.factors=nn.Parameter(torch.randn(n,self.rank)*.2)
        self.head=nn.Linear(n+(self.rank if self.degree==3 else 0),2)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def interactions(self,x):
        v=x[:,:,None]*self.factors[None,:,:]
        s1=v.sum(1);s2=v.square().sum(1);s3=v.pow(3).sum(1)
        return (s1.pow(3)-3*s1*s2+2*s3)/6
    def forward(self,x):
        values=x if self.degree==1 else torch.cat([x,self.interactions(x)],1)
        return self.head(values)
class TensorInteraction(ConditionalDensity):
    def initialize(self,x,y,parent):
        target=super().initialize(x,y,parent);torch.manual_seed(self.seed)
        self.network=FactorNet(len(self.mean),self.config);return target
    def physical(self,coordinate,parent):
        logp=coordinate*coordinate.new_tensor(self.target_scale)+coordinate.new_tensor(self.location)
        if self.origin=='parent':logp+=torch.log(parent)
        return logp.clamp(min=coordinate.new_tensor(self.bounds[0]),max=coordinate.new_tensor(self.bounds[1])).exp()
    def predict(self,x,parent=None):
        self.network.eval()
        with torch.no_grad():pred=self.physical(self.network(torch.from_numpy(self.transform(x,parent))),None if parent is None else torch.tensor(parent,dtype=torch.float32)).numpy().astype(float)
        if (self.weights==0).any():pred[:,self.weights==0]=np.asarray(parent)[:,self.weights==0]
        return pred
    @classmethod
    def load(cls,path):
        a=torch.load(path,map_location='cpu',weights_only=False);m=cls(a['config'],a['names'],a['seed'])
        for key in ('mean','scale','location','target_scale','bounds'):setattr(m,key,a[key])
        m.network=FactorNet(len(m.mean),m.config);m.network.load_state_dict(a['network']);return m
    def transform_manifest(self):
        a=super().transform_manifest();a.update(distribution=None,decision='physical WMAPE point estimate',structure='distinct-feature third-order low-rank interactions',degree=self.network.degree);return a
def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    fixed=selected_settings is not None
    if not fixed and selection_y is None:raise ValueError('Internal selection labels required')
    m=TensorInteraction(config,names,seed);m.initialize(x,y,parent)
    tx=torch.from_numpy(m.transform(x,parent));ty=torch.tensor(y,dtype=torch.float32);tp=None if parent is None else torch.tensor(parent,dtype=torch.float32)
    weights=torch.tensor(m.weights/m.weights.sum(),dtype=torch.float32);den=torch.tensor(np.mean(y,0),dtype=torch.float32)
    optimizer=torch.optim.AdamW(m.network.parameters(),lr=float(config.get('lr',.002)),weight_decay=float(config.get('weight_decay',.05)))
    gen=torch.Generator().manual_seed(seed+113);limit=int(selected_settings['epochs'] if fixed else config.get('max_epochs',250));interval=int(config.get('eval_every',5))
    batch=int(config.get('batch_size',128));patience=int(config.get('patience',35));chosen=0;best_state=copy.deepcopy(m.network.state_dict());curves=[];stale=0
    def objective(pred,truth):return float((np.abs(pred-truth).sum(0)/np.abs(truth).sum(0)*m.weights).sum()/m.weights.sum())
    if not fixed:
        p=m.predict(qx,qparent);best=objective(p,selection_y);curves.append({'epoch':0,'selection':metric(selection_y,p),'selection_objective':best})
    for epoch in range(1,limit+1):
        callback();m.network.train();losses=[]
        for ix in torch.randperm(len(x),generator=gen).split(batch):
            optimizer.zero_grad();pred=m.physical(m.network(tx[ix]),None if tp is None else tp[ix]);loss=(((pred-ty[ix]).abs()/den)*weights).sum(1).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite interaction fit')
            loss.backward();torch.nn.utils.clip_grad_norm_(m.network.parameters(),3);optimizer.step();losses.append(float(loss.detach()))
        if epoch%interval==0 or epoch==limit:
            row={'epoch':epoch,'physical_loss':float(np.mean(losses)),'train':metric(y,m.predict(x,parent))}
            if not fixed:
                p=m.predict(qx,qparent);value=objective(p,selection_y);row.update(selection=metric(selection_y,p),selection_objective=value)
                if value<best-1e-10:best=value;chosen=epoch;stale=0;best_state=copy.deepcopy(m.network.state_dict())
                else:stale+=interval
            else:row['stage']='fixed_epoch_refit_without_query_labels'
            curves.append(row)
            if not fixed and epoch>=20 and stale>=patience:break
    if not fixed:m.network.load_state_dict(best_state)
    else:chosen=limit
    return {'model':m,'prediction':m.predict(qx,qparent),'train_prediction':m.predict(x,parent),'curves':curves,'selected_settings':{'epochs':chosen,'origin':m.origin},'selected_iterations':chosen}
