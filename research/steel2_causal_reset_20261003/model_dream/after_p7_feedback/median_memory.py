"""Cold fit-label-memory conditional median retrieval; samegraph mean control."""
import ctypes
import os

def available_gib():
    if os.name!='nt':
        with open('/proc/meminfo') as f:
            return next(float(s.split()[1])/1048576 for s in f if s.startswith('MemAvailable:'))
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=Status();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query failed')
    return s.avail/2**30

if available_gib()<5.9:raise MemoryError('Preimport RAM below5.9GiB; skip, do not wait')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import copy
import itertools
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass

DEFAULTS=dict(arm='median',width=32,max_epochs=80,patience=20,batch_size=128,lr=.001,weight_decay=.001,temperature=.12,component_scale=.25)
def guard(callback=None):
    if available_gib()<5:raise MemoryError('RAM reserve below 5GiB')
    if callback:callback()

class Prep:
    def __init__(self,x,names):
        a=np.asarray(x,float);self.names=list(names)
        self.cat=self.names.index('spout_no') if 'spout_no' in self.names else None
        self.numeric=[i for i in range(a.shape[1]) if i!=self.cat]
        self.categories=[] if self.cat is None else sorted(set(a[np.isfinite(a[:,self.cat]),self.cat].tolist()))
        self.width=max(1,len(self.categories)+1)
        z=a[:,self.numeric];self.median=np.nanmedian(np.where(np.isfinite(z),z,np.nan),axis=0)
        self.median=np.nan_to_num(self.median)
        z=np.where(np.isfinite(z),z,self.median);self.scale=np.maximum(z.std(0),1e-6)
        self.fields=len(self.numeric)+(self.cat is not None)
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=len(self.names):raise ValueError('Schema differs')
        out=np.zeros((len(a),self.fields,self.width),dtype=np.float32)
        z=a[:,self.numeric];z=np.where(np.isfinite(z),z,self.median)
        out[:,:len(self.numeric),0]=np.clip((z-self.median)/self.scale,-8,8)
        if self.cat is not None:
            lookup={v:i for i,v in enumerate(self.categories)}
            for i,v in enumerate(a[:,self.cat]):out[i,-1,lookup.get(v,len(self.categories))]=1
        return out



class ImplicitMedian(torch.autograd.Function):
    @staticmethod
    def forward(ctx,locations,scale,prob):
        if not torch.isfinite(prob).all() or (prob<0).any() or not torch.allclose(prob.sum(1),torch.ones(len(prob),dtype=prob.dtype),atol=1e-5):raise ValueError('Invalid probability')
        lo=(locations-24*scale).min(1,keepdim=True).values;hi=(locations+24*scale).max(1,keepdim=True).values
        for _ in range(40):
            mid=(lo+hi)/2;less=(prob*torch.sigmoid((mid-locations)/scale)).sum(1,keepdim=True)<.5
            lo=torch.where(less,mid,lo);hi=torch.where(less,hi,mid)
        q=(lo+hi)/2;ctx.save_for_backward(q,locations,scale,prob);return q[:,0]
    @staticmethod
    def backward(ctx,gradient):
        q,loc,s,p=ctx.saved_tensors;d=(q-loc)/s;cdf=torch.sigmoid(d);density=cdf*(1-cdf)/s
        total=(p*density).sum(1,keepdim=True).clamp_min(1e-7);g=gradient[:,None]/total
        return g*p*density,g*p*d*density,-g*cdf

def median(loc,s,p):return ImplicitMedian.apply(loc,s,p)

class Net(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.c=c
        self.metric=nn.Sequential(nn.Linear(d,c['width']),nn.Tanh(),nn.Linear(c['width'],c['width']))
        self.diagonal=nn.Parameter(torch.zeros(d));self.log_temperature=nn.Parameter(torch.zeros(()))
    def representation(self,x):return torch.cat((x*self.diagonal.clamp(-3,3).exp(),self.metric(x)),1)
    def forward(self,q,memory,labels,exclude=None):
        a=self.representation(q);b=self.representation(memory)
        distance=((a[:,None,:]-b[None,:,:])**2).mean(2)
        logits=-distance/(self.c['temperature']*self.log_temperature.clamp(-4,3).exp())
        if exclude is not None:
            logits=logits.masked_fill(torch.arange(len(memory))[None,:]==exclude[:,None],float('-inf'))
        p=torch.softmax(logits,1);loc=labels[None,:].expand(len(q),-1);s=torch.full_like(loc,self.c['component_scale'])
        prediction=(p*loc).sum(1) if self.c['arm']=='mean' else median(loc,s,p)
        return prediction,p

class Model:
    def __init__(self,prep,net,c,memory,labels,center,scale):self.prep=prep;self.net=net;self.c=c;self.memory=memory;self.labels=labels;self.center=float(center);self.scale=float(scale)
    def transform(self,x):return self.prep.transform(x).reshape(len(x),-1)
    def predict(self,x,parent,exclude=None):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid parent')
        z=self.transform(x);self.net.eval();m=torch.from_numpy(self.memory);labels=torch.from_numpy(self.labels)
        with torch.no_grad():
            for start in range(0,len(x),128):
                guard();q=slice(start,start+128);ex=None if exclude is None else torch.tensor(exclude[q],dtype=torch.long)
                pred,_=self.net(torch.from_numpy(z[q]),m,labels,ex);p[q,1]=np.maximum(self.center+self.scale*pred.numpy(),1e-6)
        return p
    def diagnostics(self,x):
        z=self.transform(x);self.net.eval();ent=[];dif=[];res=[]
        with torch.no_grad():
            for start in range(0,len(x),128):
                guard();q=torch.from_numpy(z[start:start+128]);pred,p=self.net(q,torch.from_numpy(self.memory),torch.from_numpy(self.labels));loc=torch.from_numpy(self.labels)[None,:].expand(len(q),-1);med=median(loc,torch.full_like(loc,self.c['component_scale']),p)
                ent.extend((-(p*p.clamp_min(1e-12).log()).sum(1)).tolist());dif.extend(((med-(p*loc).sum(1)).abs()*self.scale).tolist());res.extend(((p*torch.sigmoid((med[:,None]-loc)/self.c['component_scale'])).sum(1)-.5).abs().tolist())
        return dict(mean_neighbor_entropy=float(np.mean(ent)),median_vs_mean_min=float(np.mean(dif)),max_median_cdf_residual=float(max(res,default=0)),memory_rows=len(self.memory))
    def save(self,path):
        guard();torch.save(dict(prep=self.prep.__dict__,state=self.net.state_dict(),config=self.c,memory=self.memory,labels=self.labels,center=self.center,scale=self.scale),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=Net(prep.fields*prep.width,v['config']);net.load_state_dict(v['state']);return cls(prep,net,v['config'],v['memory'],v['labels'],v['center'],v['scale'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR fixed refit')
    c={**DEFAULTS,**config};guard(callback)
    if c['arm'] not in ('mean','median'):raise ValueError('Unknown arm')
    if selected_settings is not None:
        if any(c[k]!=selected_settings[k] for k in DEFAULTS):raise ValueError('Refit recipe differs')
        if not 0<=int(selected_settings['epochs'])<=c['max_epochs']:raise ValueError('Bad epoch')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<2 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Invalid fit')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Invalid inner labels')
    torch.manual_seed(int(seed));rng=np.random.default_rng(int(seed));prep=Prep(x,names);z=prep.transform(x).reshape(len(x),-1)
    center=float(np.median(y[:,1]));scale=max(float(np.std(y[:,1])),1e-3);labels=((y[:,1]-center)/scale).astype(np.float32)
    net=Net(z.shape[1],c);model=Model(prep,net,c,z,labels,center,scale);tx=torch.from_numpy(z);tl=torch.from_numpy(labels);truth=torch.tensor(y[:,1],dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);budget=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs'])
    curves=[];best=float('inf');chosen=0;stale=0;state=copy.deepcopy(net.state_dict())
    for epoch in range(budget+1):
        guard(callback);train=model.predict(x,parent,exclude=np.arange(len(x)));row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(train[:,1]-y[:,1]).mean()),fit_self_support_labels_excluded=True)
        if selection_y is not None:
            value=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=value
            if value<best-1e-10:best=value;chosen=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=c['patience']):break
        order=rng.permutation(len(x));net.train()
        for start in range(0,len(x),c['batch_size']):
            guard(callback);idx=order[start:start+c['batch_size']];opt.zero_grad();pred,_=net(tx[idx],tx,tl,torch.tensor(idx,dtype=torch.long));physical=(center+scale*pred).clamp_min(1e-6);loss=(physical-truth[idx]).abs().mean()/float(y[:,1].mean())
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            guard(callback);loss.backward();guard(callback);nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();guard(callback)
    if selection_y is not None:net.load_state_dict(state)
    else:chosen=budget
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent,exclude=np.arange(len(x))),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics={**model.diagnostics(query_x),'origin':'cold full Time function','fit_memory_only':True,'fit_self_support_labels_excluded':True,'query_labels_in_fit':False,'parent_Time_used':False,'target_units':dict(Iron='t',Time='min'),'same_train_serving_function':True})
