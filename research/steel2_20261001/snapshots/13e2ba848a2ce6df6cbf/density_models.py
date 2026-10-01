"""Continuous conditional Laplace distributions; deploy their physical median.

This does not bin labels or learn artificial Gaussian noise. Mixture likelihood
is a deliberately different learning objective; internal physical WMAPE selects
epochs. Train-only scaling and genuine OOF parents define a residual origin.
"""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn

def metric(y,p):
    w=np.abs(np.asarray(y)-p).sum(0)/np.abs(y).sum(0)
    return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'score':float(100-50*w.sum())}
class DensityNet(nn.Module):
    def __init__(self,n,config):
        super().__init__();self.config=dict(config);self.k=int(config.get('components',3))
        width=int(config.get('width',32))
        self.body=nn.Sequential(nn.Linear(n,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.head=nn.Linear(width,2*self.k*3)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def parameters_of_density(self,x):
        out=self.head(self.body(x)).reshape(-1,2,self.k,3)
        # Distinct initial components avoid a permanently symmetric mixture.
        offsets=torch.zeros(1,device=x.device) if self.k==1 else torch.linspace(-.3,.3,self.k,device=x.device)
        loc=out[:,:,:,0]+offsets
        scale=torch.nn.functional.softplus(out[:,:,:,1])+0.05
        logweights=out[:,:,:,2].log_softmax(-1)
        return loc,scale,logweights
    def nll(self,x,target):
        loc,scale,weights=self.parameters_of_density(x)
        logs=weights-torch.log(2*scale)-(target[:,:,None]-loc).abs()/scale
        return -torch.logsumexp(logs,dim=-1)
    def median(self,x):
        loc,scale,lw=self.parameters_of_density(x)
        lo=(loc-30*scale).amin(-1);hi=(loc+30*scale).amax(-1)
        for _ in range(40):
            middle=(lo+hi)/2;z=(middle[:,:,None]-loc)/scale
            cdf=torch.where(z<0,.5*torch.exp(z.clamp(max=0)),1-.5*torch.exp((-z).clamp(max=0)))
            mass=(cdf*lw.exp()).sum(-1)
            lo=torch.where(mass<.5,middle,lo);hi=torch.where(mass<.5,hi,middle)
        return (lo+hi)/2
class ConditionalDensity:
    def __init__(self,config,names,seed):
        self.config=dict(config);self.names=list(names);self.seed=int(seed)
        self.origin=config.get('origin','parent');self.weights=np.asarray(config.get('task_weights',[0,1]),float)
        if self.origin not in ('parent','independent'):raise ValueError('Invalid origin')
    def values(self,x,parent):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=len(self.names) or not np.isfinite(x).all():raise ValueError('Finite named features required')
        if self.origin=='parent' or (self.weights==0).any():
            parent=np.asarray(parent,float)
            if parent.shape!=(len(x),2) or not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Legal positive parent required')
        return np.column_stack([x,np.log(parent)]) if self.config.get('parent_context',False) else x
    def initialize(self,x,y,parent):
        values=self.values(x,parent);self.mean=values.mean(0);self.scale=np.maximum(values.std(0),1e-6)
        targets=np.log(y/parent) if self.origin=='parent' else np.log(y)
        self.location=np.zeros(2) if self.origin=='parent' else np.median(targets,axis=0)
        self.target_scale=np.maximum(targets.std(0),.01)
        self.bounds=np.log(np.stack([y.min(0)*.25,y.max(0)*4]))
        torch.set_num_threads(1);torch.manual_seed(self.seed);self.network=DensityNet(values.shape[1],self.config)
        return ((targets-self.location)/self.target_scale).astype('float32')
    def transform(self,x,parent):return ((self.values(x,parent)-self.mean)/self.scale).astype('float32')
    def predict(self,x,parent=None):
        self.network.eval()
        with torch.no_grad():coordinate=self.network.median(torch.from_numpy(self.transform(x,parent))).numpy()
        raw=coordinate*self.target_scale+self.location
        if self.origin=='parent':raw+=np.log(parent)
        pred=np.exp(np.clip(raw,self.bounds[0],self.bounds[1]))
        if (self.weights==0).any():pred[:,self.weights==0]=np.asarray(parent)[:,self.weights==0]
        return pred
    def save(self,path):
        torch.save({'config':self.config,'names':self.names,'seed':self.seed,'mean':self.mean,'scale':self.scale,'location':self.location,
            'target_scale':self.target_scale,'bounds':self.bounds,'network':self.network.state_dict()},path)
    @classmethod
    def load(cls,path):
        a=torch.load(path,map_location='cpu',weights_only=False);m=cls(a['config'],a['names'],a['seed'])
        for key in ('mean','scale','location','target_scale','bounds'):setattr(m,key,a[key])
        m.network=DensityNet(len(m.mean),m.config);m.network.load_state_dict(a['network']);return m
    def transform_manifest(self):return {'origin':self.origin,'names':self.names,'feature_mean':self.mean.tolist(),'feature_scale':self.scale.tolist(),
        'target_location':self.location.tolist(),'target_scale':self.target_scale.tolist(),'distribution':'continuous Laplace mixture','deployment':'conditional CDF median'}
def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    fixed=selected_settings is not None
    if not fixed and selection_y is None:raise ValueError('Only internal selection labels can select epochs')
    m=ConditionalDensity(config,names,seed);target=m.initialize(np.asarray(x),np.asarray(y),parent)
    tx=torch.from_numpy(m.transform(x,parent));ty=torch.from_numpy(target)
    weights=torch.tensor(m.weights/m.weights.sum(),dtype=torch.float32)
    optimizer=torch.optim.AdamW(m.network.parameters(),lr=float(config.get('lr',.002)),weight_decay=float(config.get('weight_decay',.01)))
    generator=torch.Generator().manual_seed(seed+41);limit=int(selected_settings['epochs'] if fixed else config.get('max_epochs',200))
    interval=int(config.get('eval_every',5));batch=int(config.get('batch_size',128));patience=int(config.get('patience',35))
    chosen=0;best_state=copy.deepcopy(m.network.state_dict());curves=[];stale=0
    def objective(p,truth):
        w=np.abs(p-truth).sum(0)/np.abs(truth).sum(0)
        return float((w*m.weights).sum()/m.weights.sum())
    if not fixed:
        p=m.predict(qx,qparent);best=objective(p,selection_y);curves.append({'epoch':0,'selection':metric(selection_y,p),'selection_objective':best})
    for epoch in range(1,limit+1):
        callback();m.network.train();losses=[]
        for ix in torch.randperm(len(x),generator=generator).split(batch):
            optimizer.zero_grad();loss=(m.network.nll(tx[ix],ty[ix])*weights).sum(1).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite conditional density')
            loss.backward();torch.nn.utils.clip_grad_norm_(m.network.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
        if epoch%interval==0 or epoch==limit:
            row={'epoch':epoch,'train_nll':float(np.mean(losses)),'train':metric(y,m.predict(x,parent))}
            if not fixed:
                p=m.predict(qx,qparent);value=objective(p,selection_y);row.update(selection=metric(selection_y,p),selection_objective=value)
                if value<best-1e-10:best=value;chosen=epoch;stale=0;best_state=copy.deepcopy(m.network.state_dict())
                else:stale+=interval
            else:row['stage']='fixed_epoch_refit_without_query_labels'
            curves.append(row)
            if not fixed and epoch>=20 and stale>=patience:break
    if not fixed:m.network.load_state_dict(best_state)
    else:chosen=limit
    return {'model':m,'prediction':m.predict(qx,qparent),'train_prediction':m.predict(x,parent),'curves':curves,
        'selected_settings':{'epochs':chosen,'origin':m.origin},'selected_iterations':chosen}
