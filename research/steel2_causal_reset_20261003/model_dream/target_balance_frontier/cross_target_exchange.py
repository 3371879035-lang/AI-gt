"""Two physical-target streams with learned channelwise cross-stitch exchange.

Original tabular adaptation, not CVPR benchmark/code reproduction.
Cold fit-target medians; official fit labels only. Both parents are unused.
Control and treatment own identical streams/parameters/initialization; only
off-diagonal intermediate feature exchange is blocked in the control.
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
DEFAULTS=dict(arm='exchange',width=48,max_epochs=180,patience=25,batch_size=128,lr=.001,weight_decay=.001)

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
        super().__init__();self.c=dict(c);w=c['width']
        self.first=nn.ModuleList([nn.Linear(numeric+categories,w) for _ in range(2)])
        self.second=nn.ModuleList([nn.Linear(w,w) for _ in range(2)])
        self.heads=nn.ModuleList([nn.Linear(w,1) for _ in range(2)])
        for h in self.heads:nn.init.zeros_(h.weight);nn.init.zeros_(h.bias)
        self.raw_exchange=nn.Parameter(torch.zeros(2,w,2,2))
        self.register_buffer('identity',torch.eye(2))
        self.register_buffer('origin',torch.tensor(float(np.log(np.expm1(1.))),dtype=torch.float32))
    def matrices(self):
        mask=torch.ones_like(self.identity) if self.c['arm']=='exchange' else self.identity
        # Diagonal adaptation is learned in both arms; off-diagonal treatment
        # can transmit signed features and cross-target gradients, not labels.
        return self.identity[None,None]+self.raw_exchange*mask[None,None]
    def mix(self,h,stage):
        return torch.einsum('wij,njw->niw',self.matrices()[stage],h)
    def encode(self,x,cat):
        z=torch.cat((x,cat),1)
        h=torch.stack([nn.functional.silu(f(z)) for f in self.first],1)
        h=self.mix(h,0)
        h=torch.stack([nn.functional.silu(f(h[:,j])) for j,f in enumerate(self.second)],1)
        return self.mix(h,1)
    def forward(self,x,cat):
        h=self.encode(x,cat)
        logits=torch.cat([head(h[:,j]) for j,head in enumerate(self.heads)],1)
        return nn.functional.softplus(self.origin+logits)+1e-6

class Model:
    def __init__(self,c,prep,net,scale):self.c=c;self.prep=prep;self.net=net;self.scale=np.asarray(scale,float).copy()
    def predict(self,x,parent):
        guard()
        if np.asarray(parent).shape!=(len(x),2):raise ValueError('Matching parent schema')
        z,cat=self.prep.transform(x);self.net.eval();p=np.empty((len(x),2),float)
        with torch.no_grad():
            for k in range(0,len(z),128):
                guard();p[k:k+128]=self.scale*self.net(torch.from_numpy(z[k:k+128]),torch.from_numpy(cat[k:k+128])).numpy()
        if not np.isfinite(p).all() or (p<=0).any():raise FloatingPointError('Invalid physical predictions')
        return p
    def save(self,path):
        guard();torch.save(dict(config=self.c,prep=self.prep.__dict__,state=self.net.state_dict(),scale=self.scale),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);p=Prep.__new__(Prep);p.__dict__.update(v['prep'])
        net=Net(len(p.num),len(p.levels)+1,v['config']);net.load_state_dict(v['state']);return cls(v['config'],p,net,v['scale'])

def physical_metrics(y,p):
    mae=np.abs(y-p).mean(0);wmape=np.abs(y-p).sum(0)/y.sum(0)
    return dict(iron_mae_t=float(mae[0]),time_mae_min=float(mae[1]),wmape_sum=float(wmape.sum()),score=float(100-50*wmape.sum()))

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR frozen refit')
    guard(callback)
    if set(config)-set(DEFAULTS):raise ValueError('Unknown config')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('exchange','private') or any(c[k]!=v for k,v in DEFAULTS.items() if k!='arm'):raise ValueError('Fixed recipe only')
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
    net=Net(z.shape[1],cat.shape[1],c);scale=np.median(y,0);normalizer=y.mean(0);model=Model(c,prep,net,scale)
    tx=torch.from_numpy(z);tc=torch.from_numpy(cat);truth=torch.tensor(y,dtype=torch.float32)
    ts=torch.tensor(scale,dtype=torch.float32);tn=torch.tensor(normalizer,dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    best=float('inf');epoch_best=0;state=copy.deepcopy(net.state_dict());curves=[];stale=0
    budget=c['max_epochs'] if selection_y is not None else selected_settings['epochs']
    for epoch in range(budget+1):
        guard(callback);fm=physical_metrics(y,model.predict(x,parent));row=dict(epoch=epoch,**{'fit_'+k:v for k,v in fm.items()})
        if selection_y is not None:
            vm=physical_metrics(selection_y,model.predict(query_x,query_parent));row.update({'selection_'+k:v for k,v in vm.items()});val=vm['wmape_sum']
            if val<best-1e-10:best=val;epoch_best=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=c['patience']):break
        net.train();order=rng.permutation(len(x))
        for k in range(0,len(x),c['batch_size']):
            guard(callback);idx=order[k:k+c['batch_size']];opt.zero_grad()
            loss=((ts*net(tx[idx],tc[idx])-truth[idx]).abs()/tn).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite physical loss')
            loss.backward();opt.step()
    if selection_y is not None:net.load_state_dict(state)
    else:epoch_best=budget
    exchange=net.matrices().detach().numpy()
    offdiag=np.r_[exchange[:,:,0,1].ravel(),exchange[:,:,1,0].ravel()]
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':epoch_best},curves=curves,
        diagnostics=dict(fit_rows=len(x),cold_full_Iron_and_Time=True,both_parent_targets_used=False,target_units=dict(Iron='t',Time='min'),selection_metric='physical WMAPE sum; official score100-50sum',offdiagonal_exchange_L2=float(np.linalg.norm(offdiag)),offdiagonal_exchange_nonzero_count=int((offdiag!=0).sum()),sharing_is_intermediate_feature_not_output_label=True,outer_labels_in_fit=False))
