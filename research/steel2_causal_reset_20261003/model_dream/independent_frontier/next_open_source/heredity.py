"""Explicit neural pair residual topology: strong heredity versus independent edges.

No data/teacher/model loading occurs on import. Fits use only supplied fit labels.
Architecture idea is implemented independently; no external weights or packages.
"""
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
import copy
import itertools
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass

DEFAULTS=dict(arm='heredity',hidden=8,max_epochs=180,patience=25,batch_size=128,
              lr=.001,weight_decay=.001,edge_cost=.003)

def guard(callback=None):
    if available_gib()<5:raise MemoryError('RAM reserve below5GiB')
    if callback:callback()

def concrete(alpha,u):
    u=u.clamp(1e-6,1-1e-6)
    return (torch.sigmoid((u.log()-torch.log1p(-u)+alpha)/(2/3))*1.2-.1).clamp(0,1)

def deterministic(alpha):return (alpha.sigmoid()*1.2-.1).clamp(0,1)
def presence(alpha):return torch.sigmoid(alpha-(2/3)*np.log(.1/1.1))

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

class Net(nn.Module):
    def __init__(self,fields,width,c):
        super().__init__();self.c=dict(c);h=c['hidden'];pairs=list(itertools.combinations(range(fields),2))
        self.register_buffer('left',torch.tensor([a for a,b in pairs],dtype=torch.long))
        self.register_buffer('right',torch.tensor([b for a,b in pairs],dtype=torch.long))
        self.main_w=nn.Parameter(torch.randn(fields,width,h)/max(width,1)**.5)
        self.main_b=nn.Parameter(torch.zeros(fields,h));self.main_out=nn.Parameter(torch.zeros(fields,h))
        self.pair_w=nn.Parameter(torch.randn(len(pairs),2*width,h)/(2*width)**.5)
        self.pair_b=nn.Parameter(torch.zeros(len(pairs),h));self.pair_out=nn.Parameter(torch.zeros(len(pairs),h))
        self.intercept=nn.Parameter(torch.zeros(()))
        # Same initialization, parameter graph, RNG and optimizer in both arms.
        self.alpha_main=nn.Parameter(torch.full((fields,),2.0))
        self.alpha_pair=nn.Parameter(torch.full((len(pairs),),2.0))
    def gates(self,stochastic=False):
        if stochastic:
            m=concrete(self.alpha_main,torch.rand_like(self.alpha_main))
            p=concrete(self.alpha_pair,torch.rand_like(self.alpha_pair))
        else:m=deterministic(self.alpha_main);p=deterministic(self.alpha_pair)
        if self.c['arm']=='heredity':p=p*m[self.left]*m[self.right]
        return m,p
    def expected_cost(self):
        m=presence(self.alpha_main);p=presence(self.alpha_pair)
        if self.c['arm']=='heredity':p=p*m[self.left]*m[self.right]
        return (m.sum()+p.sum())/(len(m)+len(p))
    def forward(self,x,stochastic=False):
        m,p=self.gates(stochastic)
        # Anchor subtraction makes every pair branch a pure interaction at the
        # current-fit numeric median (and all-zero nominal reference).
        a=x[:,self.left];b=x[:,self.right]
        wa=self.pair_w[:,:x.shape[2]];wb=self.pair_w[:,x.shape[2]:]
        qa=torch.einsum('npd,pdh->nph',a,wa);qb=torch.einsum('npd,pdh->nph',b,wb)
        bias=self.pair_b
        pair=torch.tanh(qa+qb+bias)-torch.tanh(qa+bias)-torch.tanh(qb+bias)+torch.tanh(bias)
        main=torch.tanh(torch.einsum('nfd,fdh->nfh',x,self.main_w)+self.main_b)-torch.tanh(self.main_b)
        return self.intercept+(main*self.main_out*m[None,:,None]).sum((1,2))/max(len(m),1)**.5+(pair*self.pair_out*p[None,:,None]).sum((1,2))/max(len(p),1)**.5

class Model:
    def __init__(self,prep,net,c,scale):self.prep=prep;self.net=net;self.c=c;self.scale=float(scale)
    def predict(self,x,parent):
        guard();self.net.eval();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Finite positive parent required')
        tx=self.prep.transform(x)
        with torch.no_grad():
            for j in range(0,len(tx),128):
                guard();d=self.net(torch.from_numpy(tx[j:j+128])).numpy()*self.scale
                p[j:j+128,1]=np.maximum(p[j:j+128,1]+d,1e-6)
        return p
    def save(self,path):
        torch.save(dict(prep=self.prep.__dict__,state=self.net.state_dict(),config=self.c,scale=self.scale),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Prep.__new__(Prep);prep.__dict__.update(v['prep'])
        net=Net(prep.fields,prep.width,v['config']);net.load_state_dict(v['state'])
        return cls(prep,net,v['config'],v['scale'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection labels XOR fixed settings')
    guard(callback);c={**DEFAULTS,**config}
    if c['arm'] not in ('heredity','independent'):raise ValueError('Unknown arm')
    if selected_settings is not None:
        for k in DEFAULTS:
            if c[k]!=selected_settings[k]:raise ValueError('Refit recipe differs')
        if not 0<=int(selected_settings['epochs'])<=int(c['max_epochs']):raise ValueError('Invalid fixed stage')
    x=np.asarray(x,float);y=np.asarray(y,float);parent=np.asarray(parent,float)
    if y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Invalid fit labels/parent')
    if not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Invalid fit parent')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Invalid inner labels')
    torch.manual_seed(int(seed));rng=np.random.default_rng(int(seed));prep=Prep(x,names)
    net=Net(prep.fields,prep.width,c);scale=max(float(y[:,1].mean()),1e-6)
    model=Model(prep,net,c,scale);tx=torch.from_numpy(prep.transform(x))
    target=torch.from_numpy(y[:,1].astype(np.float32));base=torch.from_numpy(parent[:,1].astype(np.float32))
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    curves=[];chosen=0;best=float('inf');state=copy.deepcopy(net.state_dict());stale=0
    budget=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs'])
    for epoch in range(budget+1):
        guard(callback)
        train_mae=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean())
        row=dict(epoch=epoch,fit_time_mae_min=train_mae,expected_active_fraction=float(net.expected_cost().detach()))
        if selection_y is not None:
            metric=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=metric
            if metric<best-1e-10:best=metric;chosen=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=c['patience']):break
        net.train()
        for start in range(0,len(x),c['batch_size']):
            # One epoch uses exactly one fit-only permutation in each arm.
            if start==0:order=rng.permutation(len(x))
            q=order[start:start+c['batch_size']];guard(callback);opt.zero_grad()
            pred=(base[q]+scale*net(tx[q],stochastic=True)).clamp_min(1e-6)
            risk=(pred-target[q]).abs().mean()/scale
            loss=risk+c['edge_cost']*net.expected_cost();loss.backward();opt.step()
    if selection_y is not None:net.load_state_dict(state)
    else:chosen=budget
    settings={**c,'epochs':chosen}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                selected_settings=settings,curves=curves,diagnostics=dict(query_labels_in_fit=False,fit_local_preprocessing=True,
                same_capacity_control=True,initial_prediction_exact_parent=True,mechanism='strong heredity pair topology',
                target_units=dict(Iron='t',Time='min')))
