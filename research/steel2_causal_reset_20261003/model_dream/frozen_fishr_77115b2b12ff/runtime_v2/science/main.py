"""Fit-only readout gradient variance matching; Fishr-inspired regression adaptation."""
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
FIXED=dict(width=64,max_epochs=128,selection_patience=32,update_scope='full_fit_one_step',learning_rate=.001,variance_weight=.01,gradient_smoothing_min=1.,objective='physical_Time_L1_plus_head_gradient_variance_alignment',head_origin='zero_delta_s_zero_offset')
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
    def features(self,z):return self.body(z)
def gradient_rows(hidden,raw,parent,truth,center,scale):
    # Exact per-sample head gradient of sqrt((clipped_Time-y)^2+1min^2)/MAD.
    clipped=raw.clamp(min=1e-6);r=clipped-truth
    sign=r/torch.sqrt(r.square()+1.)*(raw>=1e-6).to(raw.dtype)
    factors=torch.stack((sign*(parent-center)/scale,sign),dim=1)
    augmented=torch.cat((hidden,torch.ones((len(hidden),1),dtype=hidden.dtype)),dim=1)
    return (factors[:,:,None]*augmented[:,None,:]).reshape(len(hidden),-1)
def gradient_variances(rows,groups):
    return torch.stack([(rows[groups==g]-rows[groups==g].mean(0)).square().mean(0) for g in torch.unique(groups)])
def variance_penalty(variances,normalizer):
    return (variances-variances.mean(0)).square().mean()/normalizer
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
    def save(self,path):torch.save(dict(schema='head_variance_v1',c=self.c,prep=self.prep.state(),center=self.center,scale=self.scale,weights=None if self.net is None else self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        guard();s=torch.load(path,map_location='cpu',weights_only=True)
        if s['schema']!='head_variance_v1' or any(s['c'][k]!=v for k,v in FIXED.items()):raise ValueError('Frozen source schema')
        prep=Prep.restore(s['prep']);net=None
        if s['weights'] is not None:net=Net(len(prep.num)+len(prep.levels)+1);net.load_state_dict(s['weights']);net.eval()
        return cls(s['c'],prep,s['center'],s['scale'],net)
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR ownrefit')
    if set(config)-{'arm'} or config.get('arm','aligned') not in ('detached','aligned'):raise ValueError('Fixed paired supervision')
    c={**FIXED,'arm':config.get('arm','aligned')};x=np.asarray(x,float);y=np.asarray(y,float);parent=np.asarray(parent,float)
    if len(x)<2 or y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(y).all() or not np.isfinite(parent).all() or (y<=0).any() or (parent<=0).any():raise ValueError('Positive fit targets/OOF parents')
    if selected_settings is not None:
        if not isinstance(selected_settings.get('epochs'),(int,np.integer)) or isinstance(selected_settings['epochs'],(bool,np.bool_)):raise ValueError('Epoch must be a genuine integer')
        if any(selected_settings[k]!=v for k,v in c.items()) or not 0<=selected_settings['epochs']<=128:raise ValueError('Frozen ownfit settings')
        budget=int(selected_settings['epochs'])
    else:
        if np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (np.asarray(selection_y)<=0).any():raise ValueError('Positive inner labels')
        budget=128
    prep=Prep(x,list(names));groups=x[:,prep.cat]
    if not np.isfinite(groups).all():raise ValueError('Finite fit-only spout domains')
    levels,counts=np.unique(groups,return_counts=True)
    if len(levels)<2 or counts.min()<16:raise ValueError('At least two supported fit domains, each>=16; no query domains')
    tg=torch.from_numpy(groups);z=torch.from_numpy(prep.transform(x));center=float(np.median(y[:,1]));scale=max(float(np.median(abs(y[:,1]-center))),1e-6);normalizer=center
    model=Model(c,prep,center,scale);full=None;chosen=0;best=float('inf');updates=0;grad=[];stale=0;initial_digest=None;orders=[];curves=[dict(epoch=0,fit_time_mae_min=float(abs(parent[:,1]-y[:,1]).mean()))]
    if selection_y is not None:best=float(abs(np.asarray(query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());curves[0]['selection_time_mae_min']=best
    if budget:
        torch.manual_seed(int(seed));net=Net(z.shape[1]);initial=copy.deepcopy(net.state_dict());opt=torch.optim.Adam(net.parameters(),lr=.001);truth=torch.from_numpy(y[:,1]);p=torch.from_numpy(parent[:,1]);work=Model(c,prep,center,scale,net)
        initial_digest=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in initial.values())).hexdigest()
        # Constructor is exactly parent identity, not an approximate distilled origin.
        if not np.array_equal(work.predict(x,parent),parent):raise ValueError('Exact identity initialization')
        with torch.no_grad():
            hidden=net.features(z);v=net.head(hidden);raw=p+v[:,0]*(p-center)+scale*v[:,1]
            initial_variances=gradient_variances(gradient_rows(hidden,raw,p,truth,center,scale),tg)
            # Constant fit-only scale, not recomputed/detached from the current objective.
            variance_normalizer=max(float(initial_variances.mean())**2,1e-8)
        for epoch in range(1,budget+1):
            guard(callback);opt.zero_grad();hidden=net.features(z);v=net.head(hidden);raw=p+v[:,0]*(p-center)+scale*v[:,1]
            variances=gradient_variances(gradient_rows(hidden,raw,p,truth,center,scale),tg)
            penalty=variance_penalty(variances,variance_normalizer)
            loss=(raw.clamp(min=1e-6)-truth).abs().mean()/normalizer+.01*(penalty if c['arm']=='aligned' else penalty.detach())
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Finite risk')
            loss.backward();g=float(nn.utils.clip_grad_norm_(net.parameters(),5.))
            if not np.isfinite(g):raise FloatingPointError('Finite gradients')
            grad.append(g);opt.step();updates+=1
            with torch.no_grad():
                hidden=net.features(z);v=net.head(hidden);raw=p+v[:,0]*(p-center)+scale*v[:,1];slope=1+v[:,0]
                variances=gradient_variances(gradient_rows(hidden,raw,p,truth,center,scale),tg);penalty=variance_penalty(variances,variance_normalizer)
                row=dict(epoch=epoch,optimizer_updates=updates,fit_time_mae_min=float((raw.clamp(min=1e-6)-truth).abs().mean()),gradient_variance_penalty=float(penalty),gradient_variance_mean=float(variances.mean()),hidden_variance_mean=float(hidden.var(dim=0,unbiased=False).mean()),domain_fit_mae_min=[float((raw[tg==g].clamp(min=1e-6)-truth[tg==g]).abs().mean()) for g in torch.unique(tg)],parent_slope_abs_mean=float(slope.abs().mean()),parent_slope_min=float(slope.min()),parent_slope_max=float(slope.max()),fit_prefloor_min=float(raw.min()),fit_floor_count=int((raw<1e-6).sum()),head_motion=float((net.head.weight-initial['head.weight']).norm()),body_motion=float(sum((value-initial[k]).square().sum() for k,value in net.state_dict().items() if k.startswith('body.')).sqrt()))
            if selection_y is not None:
                metric=float(abs(work.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
                if metric<best-1e-10:best=metric;chosen=epoch;model=copy.deepcopy(work);stale=0
                else:stale+=1
            else:chosen=epoch;model=work
            curves.append(row)
            if selection_y is not None and stale>=32:break
        full=copy.deepcopy(work)
    diagnostics=dict(fit_rows=len(x),optimizer_updates=updates,learned_models_initialized=int(bool(budget)),actual_passes=len(curves)-1,initial_parameter_sha256=initial_digest,permutation_hashes=orders,prep_fingerprint=hashlib.sha256(json.dumps(prep.state(),sort_keys=True).encode()).hexdigest(),fit_center=center,fit_scale=scale,selection_stale_epochs=stale,selection_labels_used_for_checkpoint_and_stop=selection_y is not None,raw_prep_width=z.shape[1],total_preclip_gradient_norms=grad,fit_only_supervision=True,query_labels_in_fit=False,query_features_in_fit=False,Iron_serving_unchanged=True,parent_Time_in_training=True,parent_origin='Supplied matched current-fit OOF parent; ownfit rebuild originalworker',retrospective_parent_world_used=False,objective=c['objective'],domain_levels=levels.tolist(),domain_counts=counts.tolist(),variance_normalizer=variance_normalizer if budget else None,statistics_loss='sqrt((clipped_Time-y)^2+1min^2)/ownfitMAD',author_reproduction=False,convergence_proved=False,fullbatch_updates=True,collapse_or_gradient_statistics_reduction_not_generalization=True)
    return dict(model=model,learned_model=full,terminal_model=full if full is not None else model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=diagnostics)
