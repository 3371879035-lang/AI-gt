"""Cold full-function Time regression with guaranteed contractive tied depth.

Finite16-step nonlinear recurrence, not exact DEQ/PC or implicit differentiation.
Parent is consulted only for Iron preservation; its Time is never an input.
"""
import ctypes,os
def available_gib():
    if os.name!='nt':
        with open('/proc/meminfo') as f:return next(float(s.split()[1])/1048576 for s in f if s.startswith('MemAvailable:'))
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=Status();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query failed')
    return s.avail/2**30
if available_gib()<5.9:raise MemoryError('Preimport RAM below5.9GiB; do not wait')
import copy
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
NATIVE_LIMIT=threadpool_limits(limits=1)
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
DEFAULTS=dict(arm='tied_depth',width=256,latent=64,n_bins=4,steps=16,contraction=.8,
              max_epochs=256,patience=40,batch_size=128,lr=.001,weight_decay=.001)

def guard(callback=None):
    if available_gib()<5:raise MemoryError('RAM reserve below5GiB')
    if callback:callback()

class Prep:
    def __init__(self,x,names,n_bins):
        x=np.asarray(x,float);self.names=list(names);self.n_bins=n_bins
        if x.ndim!=2 or x.shape[1]!=len(names) or len(set(names))!=len(names):raise ValueError('Schema')
        self.cat=self.names.index('spout_no') if 'spout_no' in self.names else None
        self.numeric=[i for i in range(x.shape[1]) if i!=self.cat]
        if not self.numeric:raise ValueError('Numerical predictors required')
        raw=x[:,self.numeric];self.center=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in raw.T])
        raw=np.where(np.isfinite(raw),raw,self.center);self.scale=np.maximum(raw.std(0),1e-6)
        z=(raw-self.center)/self.scale;self.knots=np.quantile(z,np.linspace(0,1,n_bins+1),axis=0).T
        self.categories=[] if self.cat is None else sorted(set(x[np.isfinite(x[:,self.cat]),self.cat].tolist()))
        self.output_dim=len(self.numeric)*(n_bins+1)+(len(self.categories)+1 if self.cat is not None else 0)
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=len(self.names):raise ValueError('Query schema')
        raw=x[:,self.numeric];raw=np.where(np.isfinite(raw),raw,self.center);z=np.clip((raw-self.center)/self.scale,-8,8)
        ramps=np.clip((z[:,:,None]-self.knots[None,:,:-1])/np.maximum(np.diff(self.knots,axis=1)[None],1e-6),0,1)
        features=np.concatenate([z[:,:,None],ramps],axis=2).reshape(len(x),-1)
        if self.cat is not None:
            cat=np.zeros((len(x),len(self.categories)+1));lookup={v:i for i,v in enumerate(self.categories)}
            for row,v in enumerate(x[:,self.cat]):cat[row,lookup.get(v,len(self.categories))]=1
            features=np.c_[features,cat]
        return features.astype(np.float32)

class Net(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.c=dict(c);w=c['width'];h=c['latent']
        self.encoder=nn.Sequential(nn.Linear(d,w),nn.GELU(),nn.Linear(w,w),nn.GELU(),nn.Linear(w,h))
        self.skew_raw=nn.Parameter(torch.randn(h,h)*(.1/h**.5))
        self.readout=nn.Sequential(nn.Linear(h,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer('origin',torch.tensor(float(np.log(np.expm1(1.))),dtype=torch.float32))
    def recurrent_weight(self):
        a=self.skew_raw-self.skew_raw.T;eye=torch.eye(len(a),device=a.device,dtype=a.dtype)
        # Cayley Q=(I-A)^-1(I+A), orthogonal for real skew A. Scaling yields
        # operator norm rho<1; tanh is1-Lipschitz. No trainable norm penalty.
        q=torch.linalg.solve(eye-a,eye+a)
        return self.c['contraction']*q
    def latent_state(self,x,steps=None,diagnostics=False):
        drive=self.encoder(x);z=torch.tanh(drive);weight=self.recurrent_weight()
        count=(self.c['steps'] if self.c['arm']=='tied_depth' else 1) if steps is None else int(steps)
        trajectory=[]
        for _ in range(count):
            updated=torch.tanh(drive+z@weight.T)
            if diagnostics:trajectory.append(float(torch.linalg.vector_norm(updated-z,dim=1).max().detach()))
            z=updated
        if diagnostics:
            residual=torch.linalg.vector_norm(torch.tanh(drive+z@weight.T)-z,dim=1)
            return z,dict(state_motion_max=trajectory,fixed_point_distance_upper_bound_max=float(residual.max().detach())/(1-self.c['contraction']),
                          finite_step_not_exact_equilibrium=True)
        return z
    def forward(self,x):
        z=self.latent_state(x);return nn.functional.softplus(self.origin+self.readout(z)[:,0])+1e-6

class Model:
    def __init__(self,prep,net,c,scale):self.prep=prep;self.net=net;self.c=c;self.scale=float(scale)
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p[:,0]).all() or (p[:,0]<=0).any():raise ValueError('Matching positive Iron parent required')
        z=self.prep.transform(x);self.net.eval()
        with torch.no_grad():
            for j in range(0,len(z),128):guard();p[j:j+128,1]=self.net(torch.from_numpy(z[j:j+128])).numpy()*self.scale
        if not np.isfinite(p).all() or (p<=0).any():raise FloatingPointError('Nonfinite cold prediction')
        return p
    def save(self,path):torch.save(dict(prep=self.prep.__dict__,state=self.net.state_dict(),config=self.c,scale=self.scale),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);prep=Prep.__new__(Prep);prep.__dict__.update(v['prep'])
        net=Net(prep.output_dim,v['config']);net.load_state_dict(v['state']);return cls(prep,net,v['config'],v['scale'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection labels XOR fixed settings')
    guard(callback);c={**DEFAULTS,**config}
    if c['arm'] not in ('one_pass','tied_depth') or not 0<c['contraction']<1:raise ValueError('Invalid map recipe')
    if selected_settings is not None:
        for k in DEFAULTS:
            if c[k]!=selected_settings[k]:raise ValueError('Refit recipe differs')
        if not 0<=int(selected_settings['epochs'])<=c['max_epochs']:raise ValueError('Fixed-stage range')
    x=np.asarray(x,float);y=np.asarray(y,float);parent=np.asarray(parent,float)
    if len(x)<16 or y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Official FIT labels')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
    prep=Prep(x,names,c['n_bins']);torch.manual_seed(int(seed));rng=np.random.default_rng(int(seed));net=Net(prep.output_dim,c)
    scale=float(np.median(y[:,1]));normalizer=float(np.mean(y[:,1]));model=Model(prep,net,c,scale)
    z=torch.from_numpy(prep.transform(x));truth=torch.tensor(y[:,1],dtype=torch.float32)
    optimizer=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    curves=[];best=float('inf');chosen=0;stale=0;state=copy.deepcopy(net.state_dict())
    budget=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs'])
    for epoch in range(budget+1):
        guard(callback);row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()))
        if selection_y is not None:
            metric=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=metric
            if metric<best-1e-10:best=metric;chosen=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=c['patience']):break
        net.train();order=rng.permutation(len(x))
        for k in range(0,len(x),c['batch_size']):
            guard(callback);q=order[k:k+c['batch_size']];optimizer.zero_grad()
            loss=(scale*net(z[q])-truth[q]).abs().mean()/normalizer;loss.backward();optimizer.step()
    if selection_y is not None:net.load_state_dict(state)
    else:chosen=budget
    with torch.no_grad():_,latent_report=net.latent_state(z[:min(64,len(z))],diagnostics=True)
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=dict(**latent_report,fit_rows=len(x),
        parent_time_not_used=True,cold_full_function=True,outer_labels_in_fit=False,target_units=dict(Iron='t',Time='min')))
