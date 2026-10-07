"""Exact interval parent-channel robust supervision, identity-origin affine calibration."""
import os,ctypes,copy,pathlib,json,hashlib
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
if free()<5.9:raise MemoryError('Preimport5.9GiB; no waiting')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np,torch
from torch import nn
from threadpoolctl import threadpool_limits
torch.set_num_threads(1);NATIVE=threadpool_limits(limits=1)
FIXED=dict(width=64,max_epochs=128,selection_patience=32,batch_size=128,learning_rate=.001,parent_fraction=.01,objective='positive_clipped_physical_Time_L1',head_origin='zero_delta_s_zero_offset')
def guard(callback=None):
    if free()<5:raise MemoryError('Runtime reserve5GiB')
    if callback:callback()
class Prep:
    def __init__(self,x,names):
        self.names=list(names);self.cat=self.names.index('spout_no');self.num=[i for i in range(len(names)) if i!=self.cat]
        self.center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0);self.center=np.where(np.isfinite(self.center),self.center,0.)
        f=np.where(np.isfinite(x),x,self.center);self.scale=np.maximum(f[:,self.num].std(0),1e-6);self.levels=sorted(set(f[:,self.cat].tolist()))
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=len(self.names):raise ValueError('Input schema')
        f=np.where(np.isfinite(x),x,self.center);cat=np.column_stack([f[:,self.cat]==v for v in self.levels]);return np.c_[np.tanh((f[:,self.num]-self.center[self.num])/(2*self.scale)),cat,~cat.any(1)].astype(np.float64)
    def state(self):return dict(names=self.names,cat=self.cat,num=self.num,center=self.center.tolist(),scale=self.scale.tolist(),levels=self.levels)
    @classmethod
    def restore(cls,s):
        p=cls.__new__(cls);p.__dict__.update(s);p.center=np.asarray(p.center);p.scale=np.asarray(p.scale);return p
class Net(nn.Module):
    def __init__(self,d):
        super().__init__();self.body=nn.Sequential(nn.Linear(d,64,dtype=torch.float64),nn.SiLU(),nn.Linear(64,64,dtype=torch.float64),nn.SiLU());self.head=nn.Linear(64,2,dtype=torch.float64);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,z):return self.head(self.body(z))
def physical_errors(delta,offset,p,truth,center,scale):
    # For fixed X, prediction is affine in scalar parent p; clipped range extrema
    # and maximum absolute error occur at interval endpoints, even slope<0.
    raw=p+delta*(p-center)+scale*offset;slope=1+delta;epsilon=.01*p
    low=raw-epsilon*slope;high=raw+epsilon*slope
    nominal=(raw.clamp(min=1e-6)-truth).abs();worst=torch.maximum((low.clamp(min=1e-6)-truth).abs(),(high.clamp(min=1e-6)-truth).abs())
    return nominal,worst,raw,low,high,slope
class Model:
    def __init__(self,c,prep,center,scale,net=None):self.c=c;self.prep=prep;self.center=center;self.scale=scale;self.net=net
    def values(self,x,parent):
        with torch.no_grad():
            v=self.net(torch.from_numpy(self.prep.transform(x))).numpy();return parent[:,1]+v[:,0]*(parent[:,1]-self.center)+self.scale*v[:,1],1+v[:,0]
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Positive matched parent')
        if self.net is not None:
            raw,_=self.values(x,p)
            if not np.isfinite(raw).all():raise FloatingPointError('Finite Time')
            p[:,1]=np.maximum(raw,1e-6)
        return p
    def save(self,path):torch.save(dict(schema='parent_interval_v1',c=self.c,prep=self.prep.state(),center=self.center,scale=self.scale,weights=None if self.net is None else self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        guard();s=torch.load(path,map_location='cpu',weights_only=True)
        if s['schema']!='parent_interval_v1' or any(s['c'][k]!=v for k,v in FIXED.items()):raise ValueError('Frozen source schema')
        prep=Prep.restore(s['prep']);net=None
        if s['weights'] is not None:net=Net(len(prep.num)+len(prep.levels)+1);net.load_state_dict(s['weights']);net.eval()
        return cls(s['c'],prep,s['center'],s['scale'],net)
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR ownrefit')
    if set(config)-{'arm'} or config.get('arm','interval') not in ('nominal','interval'):raise ValueError('Fixed paired supervision')
    c={**FIXED,'arm':config.get('arm','interval')};x=np.asarray(x,float);y=np.asarray(y,float);parent=np.asarray(parent,float)
    if len(x)<2 or y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(y).all() or not np.isfinite(parent).all() or (y<=0).any() or (parent<=0).any():raise ValueError('Positive fit targets/OOF parents')
    if selected_settings is not None:
        if not isinstance(selected_settings.get('epochs'),(int,np.integer)) or isinstance(selected_settings['epochs'],(bool,np.bool_)):raise ValueError('Epoch must be a genuine integer')
        if any(selected_settings[k]!=v for k,v in c.items()) or not 0<=selected_settings['epochs']<=128:raise ValueError('Frozen ownfit settings')
        budget=int(selected_settings['epochs'])
    else:
        if np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (np.asarray(selection_y)<=0).any():raise ValueError('Positive inner labels')
        budget=128
    prep=Prep(x,list(names));z=torch.from_numpy(prep.transform(x));center=float(np.median(y[:,1]));scale=max(float(np.median(abs(y[:,1]-center))),1e-6);normalizer=center
    model=Model(c,prep,center,scale);full=None;chosen=0;best=float('inf');updates=0;grad=[];stale=0;initial_digest=None;orders=[];curves=[dict(epoch=0,fit_time_mae_min=float(abs(parent[:,1]-y[:,1]).mean()))]
    if selection_y is not None:best=float(abs(np.asarray(query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());curves[0]['selection_time_mae_min']=best
    if budget:
        torch.manual_seed(int(seed));net=Net(z.shape[1]);initial=copy.deepcopy(net.state_dict());opt=torch.optim.Adam(net.parameters(),lr=.001);rng=np.random.default_rng(int(seed));truth=torch.from_numpy(y[:,1]);p=torch.from_numpy(parent[:,1]);work=Model(c,prep,center,scale,net)
        initial_digest=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in initial.values())).hexdigest()
        # Constructor is exactly parent identity, not an approximate distilled origin.
        if not np.array_equal(work.predict(x,parent),parent):raise ValueError('Exact identity initialization')
        for epoch in range(1,budget+1):
            order=rng.permutation(len(x))
            orders.append(hashlib.sha256(order.astype('<i8').tobytes()).hexdigest())
            for start in range(0,len(x),128):
                guard(callback);q=order[start:start+128];opt.zero_grad();v=net(z[q]);nom,worst,*_=physical_errors(v[:,0],v[:,1],p[q],truth[q],center,scale);loss=(worst if c['arm']=='interval' else nom).mean()/normalizer
                if not bool(torch.isfinite(loss)):raise FloatingPointError('Finite risk')
                loss.backward();g=float(nn.utils.clip_grad_norm_(net.parameters(),5.))
                if not np.isfinite(g):raise FloatingPointError('Finite gradients')
                grad.append(g);opt.step();updates+=1
            with torch.no_grad():
                v=net(z);nom,worst,raw,low,high,slope=physical_errors(v[:,0],v[:,1],p,truth,center,scale)
                row=dict(epoch=epoch,optimizer_updates=updates,fit_time_mae_min=float(nom.mean()),fit_interval_worst_mae_min=float(worst.mean()),parent_slope_abs_mean=float(slope.abs().mean()),parent_slope_min=float(slope.min()),parent_slope_max=float(slope.max()),fit_prefloor_min=float(raw.min()),fit_floor_count=int((raw<1e-6).sum()),interval_endpoint_floor_count=int((low<1e-6).sum()+(high<1e-6).sum()),head_motion=float((net.head.weight-initial['head.weight']).norm()),body_motion=float(sum((v-initial[k]).square().sum() for k,v in net.state_dict().items() if k.startswith('body.')).sqrt()))
            if selection_y is not None:
                metric=float(abs(work.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
                if metric<best-1e-10:best=metric;chosen=epoch;model=copy.deepcopy(work);stale=0
                else:stale+=1
            else:chosen=epoch;model=work
            curves.append(row)
            if selection_y is not None and stale>=32:break
        full=copy.deepcopy(work)
    diagnostics=dict(fit_rows=len(x),optimizer_updates=updates,learned_models_initialized=int(bool(budget)),actual_passes=len(curves)-1,initial_parameter_sha256=initial_digest,permutation_hashes=orders,prep_fingerprint=hashlib.sha256(json.dumps(prep.state(),sort_keys=True).encode()).hexdigest(),fit_center=center,fit_scale=scale,selection_stale_epochs=stale,selection_labels_used_for_checkpoint_and_stop=selection_y is not None,raw_prep_width=z.shape[1],total_preclip_gradient_norms=grad,fit_only_supervision=True,query_labels_in_fit=False,query_features_in_fit=False,Iron_serving_unchanged=True,parent_Time_in_training=True,parent_origin='Supplied matched current-fit OOF parent only; original worker rebuilds ownfit OOF',retrospective_parent_world_used=False,uncertainty_fraction=.01,uncertainty_estimated_from_inner_or_official=False,objective='Interval arm exact clipped physical Time worstL1 over[(.99p),(1.01p)]; nominal arm physical TimeL1',convergence_proved=False,full_author_reproduction=False)
    return dict(model=model,learned_model=full,terminal_model=full if full is not None else model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=diagnostics)
