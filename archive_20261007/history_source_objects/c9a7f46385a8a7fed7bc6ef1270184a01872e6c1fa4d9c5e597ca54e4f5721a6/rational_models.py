"""Learned low-rank rational feature interactions, with polynomial control.

The second-order numerator excludes repeated-feature squares. A learned
positive denominator damps interactions at input-dependent magnitudes. It is a
different function class from the previous unbounded third-order factor model.
The matched polynomial control removes only the denominator.
"""
import copy
import importlib.util
from pathlib import Path
import numpy as np
import torch
from torch import nn
spec=importlib.util.spec_from_file_location('_rational_density',Path(__file__).with_name('density_models.py'))
density=importlib.util.module_from_spec(spec);spec.loader.exec_module(density)
ConditionalDensity,metric=density.ConditionalDensity,density.metric


class RationalNetwork(nn.Module):
    def __init__(self,n,config):
        super().__init__()
        self.rank=int(config.get('rank',6));self.use_denominator=bool(config.get('rational',True))
        if self.rank<1:raise ValueError('Positive factor rank required')
        self.factors=nn.Parameter(torch.randn(n,self.rank)*.15)
        self.denominator=nn.Linear(n,self.rank)
        with torch.no_grad():self.denominator.weight.mul_(.2);self.denominator.bias.zero_()
        self.head=nn.Linear(n+self.rank,2)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def interaction_basis(self,x):
        v=x[:,:,None]*self.factors[None,:,:]
        numerator=.5*(v.sum(1).square()-v.square().sum(1))
        return numerator/(1+self.denominator(x).square()) if self.use_denominator else numerator

    def forward(self,x):return self.head(torch.cat([x,self.interaction_basis(x)],1))


class RationalModel(ConditionalDensity):
    def __init__(self,config,names,seed):
        super().__init__(config,names,seed)
        if self.weights.shape!=(2,) or not np.isfinite(self.weights).all() or (self.weights<0).any() or self.weights.sum()<=0:
            raise ValueError('Two finite nonnegative task weights required')

    def initialize(self,x,y,parent):
        y=np.asarray(y,float)
        if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive training targets required')
        target=super().initialize(x,y,parent)
        torch.manual_seed(self.seed);self.network=RationalNetwork(len(self.mean),self.config)
        return target

    def physical(self,coordinate,parent):
        logp=coordinate*coordinate.new_tensor(self.target_scale)+coordinate.new_tensor(self.location)
        if self.origin=='parent':logp=logp+torch.log(parent)
        return logp.clamp(min=coordinate.new_tensor(self.bounds[0]),max=coordinate.new_tensor(self.bounds[1])).exp()

    def predict(self,x,parent=None):
        self.network.eval()
        with torch.no_grad():
            values=self.network(torch.from_numpy(self.transform(x,parent)))
            pred=self.physical(values,None if parent is None else torch.tensor(parent,dtype=torch.float32)).numpy().astype(float)
        if (self.weights==0).any():pred[:,self.weights==0]=np.asarray(parent)[:,self.weights==0]
        if not np.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('Invalid rational prediction')
        return pred

    @classmethod
    def load(cls,path):
        saved=torch.load(path,map_location='cpu',weights_only=False)
        model=cls(saved['config'],saved['names'],saved['seed'])
        for key in ('mean','scale','location','target_scale','bounds'):setattr(model,key,saved[key])
        model.network=RationalNetwork(len(model.mean),model.config)
        model.network.load_state_dict(saved['network']);model.network.eval()
        return model

    def transform_manifest(self):
        m=super().transform_manifest();m.update(distribution=None,decision='Physical WMAPE',
            structure='Distinct-feature pair numerator with learned positive rational damping',
            polynomial_control=not self.network.use_denominator)
        return m


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    fixed=selected_settings is not None
    if not fixed and selection_y is None:raise ValueError('Inner selection labels required')
    rational=bool(config.get('rational',True))
    if fixed and selected_settings.get('rational',rational)!=rational:raise ValueError('Frozen function class changed')
    model=RationalModel(config,names,seed);model.initialize(x,y,parent)
    if fixed and selected_settings.get('origin',model.origin)!=model.origin:raise ValueError('Frozen origin changed')
    tx=torch.from_numpy(model.transform(x,parent));ty=torch.tensor(y,dtype=torch.float32)
    tp=None if parent is None else torch.tensor(parent,dtype=torch.float32)
    weights=torch.tensor(model.weights/model.weights.sum(),dtype=torch.float32)
    denominator=torch.tensor(np.mean(y,0),dtype=torch.float32)
    limit=int(selected_settings['epochs'] if fixed else config.get('max_epochs',200))
    interval=int(config.get('eval_every',5));batch=int(config.get('batch_size',128))
    if limit<0 or interval<1 or batch<1:raise ValueError('Invalid training budget')
    optimizer=torch.optim.AdamW(model.network.parameters(),lr=float(config.get('lr',.002)),weight_decay=float(config.get('weight_decay',.05)))
    gen=torch.Generator().manual_seed(seed+113);chosen=stale=0;curves=[]
    best_state=copy.deepcopy(model.network.state_dict())
    def objective(p,truth):return float((np.abs(p-truth).sum(0)/np.abs(truth).sum(0)*model.weights).sum()/model.weights.sum())
    if not fixed:
        p=model.predict(qx,qparent);best=objective(p,selection_y)
        curves.append({'epoch':0,'selection':metric(selection_y,p),'selection_objective':best})
    for epoch in range(1,limit+1):
        callback();model.network.train();losses=[]
        for ix in torch.randperm(len(x),generator=gen).split(batch):
            optimizer.zero_grad()
            p=model.physical(model.network(tx[ix]),None if tp is None else tp[ix])
            loss=(((p-ty[ix]).abs()/denominator)*weights).sum(1).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite rational objective')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.network.parameters(),3.);optimizer.step()
            losses.append(float(loss.detach()))
        if epoch%interval==0 or epoch==limit:
            row={'epoch':epoch,'physical_loss':float(np.mean(losses)),'train':metric(y,model.predict(x,parent))}
            if fixed:row['stage']='fixed_epoch_refit_without_query_labels'
            else:
                p=model.predict(qx,qparent);value=objective(p,selection_y)
                row.update(selection=metric(selection_y,p),selection_objective=value)
                if value<best-1e-10:best=value;chosen=epoch;stale=0;best_state=copy.deepcopy(model.network.state_dict())
                else:stale+=interval
            curves.append(row)
            if not fixed and epoch>=20 and stale>=int(config.get('patience',35)):break
    if fixed:chosen=limit
    else:model.network.load_state_dict(best_state)
    return {'model':model,'prediction':model.predict(qx,qparent),'train_prediction':model.predict(x,parent),
        'curves':curves,'selected_settings':{'epochs':chosen,'origin':model.origin,'rational':rational},'selected_iterations':chosen}
