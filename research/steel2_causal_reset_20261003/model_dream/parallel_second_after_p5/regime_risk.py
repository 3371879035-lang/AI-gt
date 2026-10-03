"""Fit-only covariate regime entropic risk; exact mean-risk samegraph control."""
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

DEFAULTS=dict(arm='entropic',width=32,max_epochs=100,patience=20,lr=.001,weight_decay=.001,groups=4,temperature=.02,min_group=16)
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


def clusters(z,k,min_group):
    # Deterministic farthest-point initialization followed by fixed 20 Lloyd steps.
    centers=[z[np.argmin(((z-z.mean(0))**2).sum(1))].copy()]
    for _ in range(1,min(k,len(z))):
        distance=((z[:,None,:]-np.asarray(centers)[None,:,:])**2).sum(2).min(1)
        centers.append(z[np.argmax(distance)].copy())
    centers=np.asarray(centers)
    for _ in range(20):
        guard();g=((z[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)
        centers=np.array([z[g==j].mean(0) if np.any(g==j) else centers[j] for j in range(len(centers))])
    # Remove smallest centers until every occupied regime is adequately supported.
    while len(centers)>1:
        g=((z[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)
        counts=np.bincount(g,minlength=len(centers))
        if counts.min()>=min_group:break
        centers=np.delete(centers,counts.argmin(),0)
    g=((z[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)
    return centers,g

class Net(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.layers=nn.Sequential(nn.Linear(d,c['width']),nn.Tanh(),nn.Linear(c['width'],c['width']),nn.Tanh(),nn.Linear(c['width'],1))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)
    def forward(self,x):return self.layers(x).squeeze(1)

def risk(errors,g,temperature,arm):
    risks=torch.stack([errors[g==j].mean() for j in torch.unique(g)])
    prior=torch.stack([(g==j).float().mean() for j in torch.unique(g)])
    if arm=='mean':objective=errors.mean();weights=prior
    else:
        objective=temperature*torch.logsumexp(risks/temperature+prior.log(),0)
        weights=torch.softmax(risks/temperature+prior.log(),0)
    return objective,risks,weights

class Model:
    def __init__(self,prep,net,c,scale,centers):self.prep=prep;self.net=net;self.c=c;self.scale=float(scale);self.centers=centers
    def representation(self,x):return self.prep.transform(x).reshape(len(x),-1)
    def regimes(self,x):
        z=self.representation(x);return ((z[:,None,:]-self.centers[None,:,:])**2).sum(2).argmin(1)
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid parent')
        z=self.representation(x);self.net.eval()
        with torch.no_grad():
            for start in range(0,len(x),128):
                guard();q=slice(start,start+128);p[q,1]=np.maximum(p[q,1]+self.scale*self.net(torch.from_numpy(z[q])).numpy(),1e-6)
        return p
    def save(self,path):
        guard();torch.save(dict(prep=self.prep.__dict__,state=self.net.state_dict(),config=self.c,scale=self.scale,centers=self.centers),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=Net(prep.fields*prep.width,v['config']);net.load_state_dict(v['state']);return cls(prep,net,v['config'],v['scale'],v['centers'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR fixed refit required')
    c={**DEFAULTS,**config};guard(callback)
    if c['arm'] not in ('mean','entropic'):raise ValueError('Unknown arm')
    if selected_settings is not None:
        if any(c[k]!=selected_settings[k] for k in DEFAULTS):raise ValueError('Refit recipe differs')
        if not 0<=int(selected_settings['epochs'])<=c['max_epochs']:raise ValueError('Bad epoch')
    x=np.asarray(x,float);y=np.asarray(y,float);parent=np.asarray(parent,float)
    if len(x)<2 or y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(y).all() or not np.isfinite(parent).all() or (y<=0).any() or (parent<=0).any():raise ValueError('Invalid fit inputs')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Invalid inner labels')
    torch.manual_seed(int(seed));prep=Prep(x,names);z=prep.transform(x).reshape(len(x),-1)
    centers,g=clusters(z,c['groups'],c['min_group']);net=Net(z.shape[1],c);scale=float(y[:,1].mean());model=Model(prep,net,c,scale,centers)
    tx=torch.from_numpy(z);tg=torch.from_numpy(g);base=torch.tensor(parent[:,1],dtype=torch.float32);target=torch.tensor(y[:,1],dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);budget=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs'])
    chosen=0;best=float('inf');stale=0;state=copy.deepcopy(net.state_dict());curves=[]
    for epoch in range(budget+1):
        guard(callback);net.eval()
        with torch.no_grad():
            pred=(base+scale*net(tx)).clamp_min(1e-6);obj,rs,ws=risk((pred-target).abs()/scale,tg,c['temperature'],c['arm'])
        row=dict(epoch=epoch,fit_time_mae_min=float((pred-target).abs().mean()),fit_objective=float(obj),group_mae_min=(rs*scale).tolist(),adversarial_weights=ws.tolist())
        if selection_y is not None:
            metric=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=metric
            if metric<best-1e-10:best=metric;chosen=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=c['patience']):break
        net.train();opt.zero_grad();pred=(base+scale*net(tx)).clamp_min(1e-6);obj,_,_=risk((pred-target).abs()/scale,tg,c['temperature'],c['arm'])
        if not torch.isfinite(obj):raise FloatingPointError('Nonfinite risk')
        obj.backward();opt.step()
    if selection_y is not None:net.load_state_dict(state)
    else:chosen=budget
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=dict(group_counts=np.bincount(g).tolist(),query_regimes=model.regimes(query_x).tolist(),fit_only_clusters=True,query_labels_in_fit=False,initial_prediction_exact_parent=True,target_units=dict(Iron='t',Time='min'),training_loss_is_pure_serving_risk=c['arm']=='mean',risk_scope='global mean' if c['arm']=='mean' else 'KL regularized worst covariate regime'))
