"""Fit-contained inverse-covariance residual representation; SAVE inspired.

Numerical predictors only enter the moment estimator. Nominal spout is a
separate onehot head input. No classical SAVE sufficiency guarantee is claimed.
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
if available_gib()<5.9:raise MemoryError('Preimport RAM below5.9GiB; skip without waiting')
import copy
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
NATIVE_LIMIT=threadpool_limits(limits=1)
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
DEFAULTS=dict(arm='slice_covariance',projection_dim=8,slices=8,cov_ridge=.01,
              width=64,max_epochs=180,patience=25,batch_size=128,lr=.001,weight_decay=.001)

def guard(callback=None):
    if available_gib()<5:raise MemoryError('RAM below5GiB reserve')
    if callback:callback()

def eigen(matrix):
    return np.linalg.eigh((matrix+matrix.T)/2)

def canonical(v):
    v=v.copy()
    for j in range(v.shape[1]):
        k=int(np.abs(v[:,j]).argmax())
        if v[k,j]<0:v[:,j]*=-1
    return v

def moment_axes(z,residual,slices,dim):
    """Global minus within-slice covariance; ridge effects cancel explicitly."""
    n,d=z.shape;order=np.argsort(residual,kind='stable')
    global_cov=(z-z.mean(0)).T@(z-z.mean(0))/n
    matrix=np.zeros((d,d));sizes=[]
    for rows in np.array_split(order,min(int(slices),max(1,n//4))):
        centered=z[rows]-z[rows].mean(0)
        cov=centered.T@centered/len(rows);contrast=global_cov-cov
        matrix+=(len(rows)/n)*(contrast@contrast);sizes.append(len(rows))
    values,vectors=eigen(matrix);indices=np.argsort(-values,kind='stable')[:min(dim,d)]
    return canonical(vectors[:,indices]),dict(slice_sizes=sizes,moment_eigenvalues_desc=values[::-1].tolist(),
        moment_trace=float(np.trace(matrix)),fit_rows=n,moment_is_fit_label_conditioned=True)

class Prep:
    def __init__(self,x,names,residual,c):
        x=np.asarray(x,float);self.names=list(names)
        if x.ndim!=2 or x.shape[1]!=len(names) or len(set(names))!=len(names):raise ValueError('Schema')
        self.cat=self.names.index('spout_no') if 'spout_no' in self.names else None
        self.numeric=[i for i in range(x.shape[1]) if i!=self.cat]
        if not self.numeric:raise ValueError('Numerical predictors required')
        raw=x[:,self.numeric]
        self.center=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in raw.T])
        raw=np.where(np.isfinite(raw),raw,self.center);self.scale=np.maximum(raw.std(0),1e-6)
        z=np.clip((raw-self.center)/self.scale,-8,8);self.zcenter=z.mean(0);z=z-self.zcenter
        cov=z.T@z/len(z);values,vectors=eigen(cov);self.whitening=(vectors/np.sqrt(np.maximum(values,0)+c['cov_ridge']))@vectors.T
        whitened=z@self.whitening;dim=min(c['projection_dim'],len(self.numeric))
        if c['arm']=='slice_covariance':self.axes,self.diagnostics=moment_axes(whitened,residual,c['slices'],dim)
        else:
            self.axes=canonical(vectors[:,np.argsort(-values,kind='stable')[:dim]])
            self.diagnostics=dict(fit_rows=len(x),moment_is_fit_label_conditioned=False,raw_pca_eigenvalues_desc=values[::-1].tolist())
        self.categories=[] if self.cat is None else sorted(set(x[np.isfinite(x[:,self.cat]),self.cat].tolist()))
        self.output_dim=dim+(len(self.categories)+1 if self.cat is not None else 0)
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=len(self.names):raise ValueError('Prediction schema')
        raw=x[:,self.numeric];raw=np.where(np.isfinite(raw),raw,self.center)
        z=(np.clip((raw-self.center)/self.scale,-8,8)-self.zcenter)@self.whitening@self.axes
        if self.cat is not None:
            cat=np.zeros((len(x),len(self.categories)+1));lookup={v:i for i,v in enumerate(self.categories)}
            for row,v in enumerate(x[:,self.cat]):cat[row,lookup.get(v,len(self.categories))]=1
            z=np.c_[z,cat]
        return z.astype(np.float32)

class Net(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.body=nn.Sequential(nn.Linear(d,c['width']),nn.GELU(),nn.Linear(c['width'],c['width']),nn.GELU())
        self.head=nn.Linear(c['width'],1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):return self.head(self.body(x))[:,0]

class Model:
    def __init__(self,prep,net,c,scale):self.prep=prep;self.net=net;self.c=c;self.scale=float(scale)
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Finite positive matching parent')
        z=self.prep.transform(x);self.net.eval()
        with torch.no_grad():
            for j in range(0,len(z),128):
                guard();delta=self.net(torch.from_numpy(z[j:j+128])).numpy()*self.scale
                p[j:j+128,1]=np.maximum(p[j:j+128,1]+delta,1e-6)
        return p
    def save(self,path):torch.save(dict(prep=self.prep.__dict__,state=self.net.state_dict(),config=self.c,scale=self.scale),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=Net(prep.output_dim,v['config']);net.load_state_dict(v['state'])
        return cls(prep,net,v['config'],v['scale'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection labels XOR fixed settings')
    guard(callback);c={**DEFAULTS,**config}
    if c['arm'] not in ('slice_covariance','pca'):raise ValueError('Unknown arm')
    if selected_settings is not None:
        for k in DEFAULTS:
            if c[k]!=selected_settings[k]:raise ValueError('Fixed recipe mismatch')
        if not 0<=int(selected_settings['epochs'])<=c['max_epochs']:raise ValueError('Fixed-stage range')
    x=np.asarray(x,float);y=np.asarray(y,float);parent=np.asarray(parent,float)
    if len(x)<16 or y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Fit targets')
    if not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Fit parent')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
    # Only official FIT labels and fold-legal FIT OOF predictions define slices.
    prep=Prep(x,names,y[:,1]-parent[:,1],c);torch.manual_seed(int(seed));rng=np.random.default_rng(int(seed))
    net=Net(prep.output_dim,c);scale=max(float(y[:,1].mean()),1e-6);model=Model(prep,net,c,scale)
    z=torch.from_numpy(prep.transform(x));truth=torch.tensor(y[:,1],dtype=torch.float32);base=torch.tensor(parent[:,1],dtype=torch.float32)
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
            prediction=(base[q]+scale*net(z[q])).clamp_min(1e-6)
            loss=(prediction-truth[q]).abs().mean()/scale;loss.backward();optimizer.step()
    if selection_y is not None:net.load_state_dict(state)
    else:chosen=budget
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=dict(**prep.diagnostics,
        fit_label_moments_rebuilt_on_own_refit=True,outer_labels_in_fit=False,target_units=dict(Iron='t',Time='min')))
