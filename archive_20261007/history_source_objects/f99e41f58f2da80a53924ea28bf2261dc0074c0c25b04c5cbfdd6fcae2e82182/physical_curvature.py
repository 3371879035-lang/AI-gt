"""Cold physical Time output with direct numeric-input Hessian supervision.

The fit-only Hessian is a regularity assumption, not measured derivative labels.
Both arms execute the same forward/Hessian graph. Serving is deterministic.
Iron is copied bitwise from the matched legal parent; parent Time is unused.
"""
import ctypes,os
def available_gib():
    if os.name!='nt':
        with open('/proc/meminfo') as f:return next(float(s.split()[1])/1048576 for s in f if s.startswith('MemAvailable:'))
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.avail/2**30
if available_gib()<5.9:raise MemoryError('Preimport RAM below5.9GiB; skip without waiting')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import copy,math
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
NATIVE_LIMIT=threadpool_limits(limits=1)
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
DEFAULTS=dict(arm='curvature',width=32,curvature_weight=.001,max_epochs=180,patience=25,
              batch_size=128,lr=.001,weight_decay=.001)

def guard(callback=None):
    if available_gib()<5:raise MemoryError('RAM reserve below5GiB')
    if callback:callback()

class Prep:
    def __init__(self,x,names):
        x=np.asarray(x,float);self.names=list(names)
        if x.ndim!=2 or x.shape[1]!=len(names) or len(set(names))!=len(names) or 'spout_no' not in names:raise ValueError('Schema')
        self.cat=names.index('spout_no');self.num=[i for i in range(len(names)) if i!=self.cat]
        raw=x[:,self.num];self.center=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in raw.T])
        raw=np.where(np.isfinite(raw),raw,self.center);self.scale=np.maximum(raw.std(0),1e-6)
        self.levels=np.unique(x[np.isfinite(x[:,self.cat]),self.cat])
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=len(self.names):raise ValueError('Prediction schema')
        raw=x[:,self.num];raw=np.where(np.isfinite(raw),raw,self.center)
        z=np.clip((raw-self.center)/self.scale,-8,8)
        cat=np.column_stack([x[:,self.cat]==v for v in self.levels]+[~np.isin(x[:,self.cat],self.levels)])
        return z.astype('float32'),cat.astype('float32')

class Net(nn.Module):
    def __init__(self,numeric,categories,c):
        super().__init__();self.c=dict(c)
        self.body=nn.Sequential(nn.Linear(numeric+categories,c['width']),nn.SiLU(),nn.Linear(c['width'],c['width']),nn.SiLU())
        self.head=nn.Linear(c['width'],1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.register_buffer('origin',torch.tensor(float(np.log(np.expm1(1.))),dtype=torch.float32))
    def forward(self,x,cat):
        return nn.functional.softplus(self.origin+self.head(self.body(torch.cat((x,cat),1)))[:,0])+1e-6

def curvature_energy(net,x,cat,v,physical_ratio=1.):
    """One Rademacher Hutchinson estimate of ||H(Time/fitmean)||F²/d.

    x is standardized/imputed/clipped numeric input, category held constant.
    No batch-coupled operations: summed autograd is per-example Hessian-vector.
    Derivatives stop at preprocessing; no distribution-wide smoothness claim.
    This differentiable penalty needs third mixed derivatives of parameters.
    """
    if not x.requires_grad or v.shape!=x.shape:raise ValueError('Hessian numeric domain')
    physical=physical_ratio*net(x,cat)
    first=torch.autograd.grad(physical.sum(),x,create_graph=True)[0]
    hv=torch.autograd.grad((first*v).sum(),x,create_graph=True)[0]
    return hv.square().sum(1).mean()/x.shape[1]

class Model:
    def __init__(self,c,prep,net,scale):self.c=c;self.prep=prep;self.net=net;self.scale=float(scale)
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p[:,0]).all() or (p[:,0]<=0).any():raise ValueError('Matching positive Iron parent')
        z,cat=self.prep.transform(x);self.net.eval()
        with torch.no_grad():
            for k in range(0,len(z),128):
                guard();p[k:k+128,1]=self.scale*self.net(torch.from_numpy(z[k:k+128]),torch.from_numpy(cat[k:k+128])).numpy()
        if not np.isfinite(p).all() or (p<=0).any():raise FloatingPointError('Invalid physical cold Time prediction')
        return p
    def save(self,path):
        guard();torch.save(dict(config=self.c,prep=self.prep.__dict__,state=self.net.state_dict(),scale=self.scale),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);p=Prep.__new__(Prep);p.__dict__.update(v['prep'])
        net=Net(len(p.num),len(p.levels)+1,v['config']);net.load_state_dict(v['state']);return cls(v['config'],p,net,v['scale'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR frozen refit')
    guard(callback)
    if set(config)-set(DEFAULTS):raise ValueError('Unknown config')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('curvature','risk_only') or any(c[k]!=v for k,v in DEFAULTS.items() if k!='arm'):raise ValueError('Fixed recipe only')
    if type(seed) is not int or not 0<=seed<2**32:raise ValueError('Integer seed')
    if selected_settings is not None:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Changed frozen recipe')
        if type(selected_settings.get('epochs')) is not int or not 0<=selected_settings['epochs']<=c['max_epochs']:raise ValueError('Frozen integer epoch')
    x,y,parent,query_x,query_parent=[np.asarray(a,float) for a in (x,y,parent,query_x,query_parent)]
    if len(x)<16 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Fit domain')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Internal labels')
    prep=Prep(x,names);z,cat=prep.transform(x);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Net(z.shape[1],cat.shape[1],c)
    scale=float(np.median(y[:,1]));normalizer=float(y[:,1].mean());model=Model(c,prep,net,scale)
    tx=torch.from_numpy(z);tc=torch.from_numpy(cat);truth=torch.tensor(y[:,1],dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    best=float('inf');epoch_best=0;state=copy.deepcopy(net.state_dict());curves=[];stale=0
    budget=c['max_epochs'] if selection_y is not None else selected_settings['epochs']
    for epoch in range(budget+1):
        guard(callback);row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()))
        if selection_y is not None:
            val=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=val
            if val<best-1e-10:best=val;epoch_best=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=c['patience']):break
        net.train();order=rng.permutation(len(x))
        for k in range(0,len(x),c['batch_size']):
            guard(callback);idx=order[k:k+c['batch_size']];opt.zero_grad()
            bx=tx[idx].detach().requires_grad_(True);bc=tc[idx]
            # The two arms consume identical seeded directions and batch orders.
            v=torch.tensor(rng.choice([-1.,1.],size=bx.shape),dtype=bx.dtype)
            risk=(scale*net(bx,bc)-truth[idx]).abs().mean()/normalizer
            penalty=curvature_energy(net,bx,bc,v,scale/normalizer)
            weight=c['curvature_weight'] if c['arm']=='curvature' else 0.
            loss=risk+weight*penalty
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite physical loss')
            loss.backward();opt.step()
    if selection_y is not None:net.load_state_dict(state)
    else:epoch_best=budget
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings={**c,'epochs':epoch_best},curves=curves,diagnostics=dict(fit_rows=len(x),cold_full_Time=True,parent_Time_used=False,
        Iron_exact_parent=True,selection_metric='Time MAE minutes',regularity_assumption_unproven=True,
        curvature_domain='standardized numeric fit X; categorical fixed; preprocessing derivative excluded',
        risk_and_regularizer_gap_explicit=True,both_arms_compute_same_Hessian_graph=True,
        outer_labels_in_fit=False,target_units=dict(Iron='t',Time='min')))
