"""GRANDE-inspired hard-tree leaf competition; bounded local adaptation.

Author architecture: https://github.com/s-marton/GRANDE (MIT).
Not an author benchmark reproduction. Hard routing uses a biased STE.
"""
import ctypes
import os
import numbers

def available_gib():
    if os.name!='nt':
        with open('/proc/meminfo') as f:
            return next(float(s.split()[1])/1048576 for s in f if s.startswith('MemAvailable:'))
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM status')
    return s.avail/2**30

if available_gib()<5.9:raise MemoryError('Preimport reserve below5.9GiB')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import copy
import hashlib
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass

DEFAULTS=dict(arm='competition',trees=64,depth=4,max_epochs=200,patience=35,batch_size=128,leaf_lr=.02,route_lr=.005,weight_lr=.005)

def guard(callback=None):
    if available_gib()<5:raise MemoryError('Available reserve below5GiB')
    if callback:callback()

class Prep:
    def __init__(self,x,names):
        a=np.asarray(x,float);self.names=list(names);self.cat=self.names.index('spout_no') if 'spout_no' in self.names else None
        self.numeric=[j for j in range(a.shape[1]) if j!=self.cat]
        self.categories=[] if self.cat is None else sorted(set(a[np.isfinite(a[:,self.cat]),self.cat].tolist()))
        z=a[:,self.numeric];self.median=np.nan_to_num(np.nanmedian(np.where(np.isfinite(z),z,np.nan),axis=0));z=np.where(np.isfinite(z),z,self.median)
        self.scale=np.maximum(z.std(0),1e-6);self.dim=len(self.numeric)+(len(self.categories)+1 if self.cat is not None else 0)
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=len(self.names):raise ValueError('Schema differs')
        z=a[:,self.numeric];z=np.where(np.isfinite(z),z,self.median);out=np.zeros((len(a),self.dim),np.float32);out[:,:len(self.numeric)]=np.clip((z-self.median)/self.scale,-8,8)
        if self.cat is not None:
            lookup={v:j for j,v in enumerate(self.categories)}
            for i,v in enumerate(a[:,self.cat]):out[i,len(self.numeric)+lookup.get(v,len(self.categories))]=1
        return out

def ste(hard,soft):return hard.detach()+(soft-soft.detach())

def path_mass(right,depth):
    mass=torch.ones((*right.shape[:2],1),dtype=right.dtype,device=right.device)
    for level in range(depth):
        p=right[:,:,2**level-1:2**(level+1)-1]
        mass=torch.stack((mass*(1-p),mass*p),-1).flatten(2)
    return mass

class Net(nn.Module):
    def __init__(self,z,c,seed):
        super().__init__();self.c=c;rng=np.random.default_rng(seed);e=c['trees'];n=2**c['depth']-1;f=z.shape[1]
        selectors=rng.normal(0,.05,(e,n,f)).astype(np.float32)
        quantiles=rng.uniform(.1,.9,(e,n))
        thresholds=np.empty((e,n,f),np.float32)
        for j in range(f):thresholds[:,:,j]=np.quantile(z[:,j],quantiles)
        leaf=rng.normal(0,.05,(e,2**c['depth'])).astype(np.float32)
        self.selectors=nn.Parameter(torch.from_numpy(selectors));self.thresholds=nn.Parameter(torch.from_numpy(thresholds));self.leaf=nn.Parameter(torch.from_numpy(leaf));self.leaf_weight=nn.Parameter(torch.zeros_like(self.leaf))
        self.register_buffer('initial_selectors',self.selectors.detach().clone());self.register_buffer('initial_thresholds',self.thresholds.detach().clone());self.register_buffer('initial_leaf',self.leaf.detach().clone())
    def routing(self,x):
        probability=self.selectors.softmax(-1);hard=torch.zeros_like(probability).scatter_(-1,probability.argmax(-1,keepdim=True),1);chosen=ste(hard,probability)
        threshold=(self.thresholds*chosen).sum(-1);value=torch.einsum('bf,enf->ben',x,chosen);margin=value-threshold[None];soft=.5+.5*margin/(1+margin.abs());right=ste((margin>0).to(soft.dtype),soft)
        return path_mass(right,self.c['depth'])
    def forward(self,x):
        route=self.routing(x);member=torch.einsum('bel,el->be',route,self.leaf);logit=torch.einsum('bel,el->be',route,self.leaf_weight)
        weight=(logit*(1. if self.c['arm']=='competition' else 0.)).softmax(-1)
        return (weight*member).sum(1),route,weight,member

class Model:
    def __init__(self,prep,net,c,center,scale,fit_digest):self.prep=prep;self.net=net;self.c=c;self.center=float(center);self.scale=float(scale);self.fit_digest=fit_digest
    def transform(self,x):return self.prep.transform(x)
    def physical(self,value):return (self.center+self.scale*value).clamp_min(1e-6)
    def predict(self,x,parent):
        guard();parent=np.asarray(parent,float)
        if parent.shape!=(len(x),2) or not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Positive parent shape')
        out=parent.copy();z=self.transform(x);self.net.eval()
        with torch.no_grad():
            for start in range(0,len(z),128):guard();out[start:start+128,1]=self.physical(self.net(torch.from_numpy(z[start:start+128]))[0]).numpy()
        return out
    def diagnostics(self,x):
        z=self.transform(x);routes=[];weights=[];members=[];clamps=0
        with torch.no_grad():
            for start in range(0,len(z),128):
                guard();value,route,w,member=self.net(torch.from_numpy(z[start:start+128]));routes.append(route.numpy());weights.append(w.numpy());members.append(member.numpy());clamps+=int((self.center+self.scale*value<1e-6).sum())
        route=np.concatenate(routes);w=np.concatenate(weights);member=np.concatenate(members);occupancy=route.sum(0)
        selected=self.net.selectors.detach().argmax(-1);initial=self.net.initial_selectors.argmax(-1)
        return dict(rows=len(z),route_mass_max_error=float(np.max(np.abs(route.sum(-1)-1))),active_leaves_per_tree_row_min=int((route>0).sum(-1).min()),active_leaves_per_tree_row_max=int((route>0).sum(-1).max()),occupied_leaf_fraction=float((occupancy>0).mean()),min_occupied_leaf_rows=int(occupancy[occupancy>0].min()),mean_weight_entropy=float((-w*np.log(np.maximum(w,1e-30))).sum(1).mean()),mean_effective_trees=float((1/(w*w).sum(1)).mean()),weight_deviation_uniform_mean=float(np.abs(w-1/self.c['trees']).mean()),weight_row_range_mean=float((w.max(1)-w.min(1)).mean()),member_spread_min=float(member.std(1).mean()*self.scale),leaf_weight_abs_max=float(self.net.leaf_weight.detach().abs().max()),changed_split_feature_count=int((selected!=initial).sum()),threshold_motion_mean=float((self.net.thresholds-self.net.initial_thresholds).detach().abs().mean()),leaf_motion_mean=float((self.net.leaf-self.net.initial_leaf).detach().abs().mean()),positivity_clamp_fraction=clamps/len(z),origin='cold fit-median-centered hard tree ensemble',parent_Time_used=False,backward='biased softmax/softsign STE; not true hard routing derivative')
    def save(self,path):guard();torch.save(dict(prep=self.prep.__dict__,state=self.net.state_dict(),config=self.c,center=self.center,scale=self.scale,fit_digest=self.fit_digest),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=Net(np.zeros((2,prep.dim),np.float32),v['config'],0);net.load_state_dict(v['state']);return cls(prep,net,v['config'],v['center'],v['scale'],v['fit_digest'])

def validate(config,seed,selected_settings):
    if set(config)-set(DEFAULTS):raise ValueError('Unknown config')
    if isinstance(seed,bool) or not isinstance(seed,numbers.Integral) or not 0<=seed<2**63:raise ValueError('Integer seed')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('uniform','competition'):raise ValueError('Unknown arm')
    for k,cap in [('trees',64),('depth',4),('max_epochs',200),('patience',35),('batch_size',128)]:
        if isinstance(c[k],bool) or not isinstance(c[k],numbers.Integral) or not (0 if k=='max_epochs' else 1)<=c[k]<=cap:raise ValueError('Finite integer budget '+k)
    if any(c[k]!=DEFAULTS[k] for k in ('leaf_lr','route_lr','weight_lr')):raise ValueError('Fixed optimizer recipe')
    if selected_settings is not None:
        if set(selected_settings)!=set(DEFAULTS)|{'epochs'} or any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Fixed selection settings')
        epoch=selected_settings['epochs']
        if isinstance(epoch,bool) or not isinstance(epoch,numbers.Integral) or not 0<=epoch<=c['max_epochs']:raise ValueError('Finite selected epoch')
    return c

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR fixed refit')
    c=validate(config,seed,selected_settings);x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
    if x.ndim!=2 or x.shape[1]!=len(names) or len(x)<4 or y.shape!=(len(x),2) or query_x.ndim!=2 or query_x.shape[1]!=x.shape[1]:raise ValueError('Fit/query shape')
    if not np.isfinite(y).all() or (y<=0).any():raise ValueError('Fit targets finite positive')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner targets')
    torch.manual_seed(int(seed));rng=np.random.default_rng(seed);prep=Prep(x,names);z=prep.transform(x);center=float(np.median(y[:,1]));scale=max(float(y[:,1].std()),1e-3);digest=hashlib.sha256(z.tobytes()).hexdigest();net=Net(z,c,seed);model=Model(prep,net,c,center,scale,digest)
    opt=torch.optim.Adam([dict(params=[net.selectors,net.thresholds],lr=c['route_lr']),dict(params=[net.leaf],lr=c['leaf_lr']),dict(params=[net.leaf_weight],lr=c['weight_lr'])],betas=(.9,.95))
    tx=torch.from_numpy(z);truth=torch.tensor(y[:,1],dtype=torch.float32);epochs=c['max_epochs'] if selected_settings is None else selected_settings['epochs'];curves=[];best=float('inf');best_epoch=0;state=None;stale=0
    def row(epoch,grad=None):
        pred=model.predict(x,parent);r=dict(epoch=epoch,fit_time_mae_min=float(np.abs(pred[:,1]-y[:,1]).mean()),diagnostics=model.diagnostics(x))
        if grad is not None:r['gradient_max']=grad
        if selection_y is not None:r['selection_time_mae_min']=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean())
        return r
    curves.append(row(0))
    if selection_y is not None:best=curves[0]['selection_time_mae_min'];state=copy.deepcopy(net.state_dict())
    for epoch in range(1,epochs+1):
        guard(callback);net.train();grads={k:0. for k in ('selectors','thresholds','leaf','leaf_weight')}
        for start in range(0,len(x),c['batch_size']):
            if start==0:order=rng.permutation(len(x))
            guard(callback);ix=order[start:start+c['batch_size']];opt.zero_grad();loss=(model.physical(net(tx[ix])[0])-truth[ix]).abs().mean()/scale
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite served physical risk')
            loss.backward()
            for k in grads:
                g=getattr(net,k).grad
                if g is None or not torch.isfinite(g).all():raise FloatingPointError('Missing/nonfinite gradient '+k)
                grads[k]=max(grads[k],float(g.abs().max()))
            nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
        r=row(epoch,grads);curves.append(r)
        if selection_y is not None:
            value=r['selection_time_mae_min']
            if value<best-1e-7:best=value;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
            if stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,curves=curves,diagnostics=model.diagnostics(query_x))
