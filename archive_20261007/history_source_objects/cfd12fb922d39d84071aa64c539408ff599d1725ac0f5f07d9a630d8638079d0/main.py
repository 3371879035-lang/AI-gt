"""Whole-function spectral-ball GroupSort regression, paired unconstrained graph."""
import ctypes,copy,hashlib,json,pathlib
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
if free()<5.9:raise MemoryError('Preimport5.9GiB')
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
torch.set_num_threads(1);NATIVE=threadpool_limits(limits=1)
FIXED=dict(hidden=64,hidden_layers=3,sort_group_size=2,max_epochs=1025,learning_rate=.001,projection_radius=1.,objective='physical_hard_Time_L1',target_scale='ownfit_MAD')

def guard(callback=None):
    if free()<5:raise MemoryError('Runtime5GiB')
    if callback:callback()
class Prep:
    def __init__(self,x,names):
        self.names=list(names);self.cat=self.names.index('spout_no');self.num=[j for j in range(len(names)) if j!=self.cat]
        self.center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0);self.center=np.where(np.isfinite(self.center),self.center,0.)
        f=np.where(np.isfinite(x),x,self.center);self.scale=np.maximum(f[:,self.num].std(0),1e-6);self.levels=sorted(set(f[:,self.cat].tolist()))
    def transform(self,x):
        f=np.where(np.isfinite(x),x,self.center);cat=np.column_stack([f[:,self.cat]==v for v in self.levels]);return np.c_[np.tanh((f[:,self.num]-self.center[self.num])/(2*self.scale)),cat,~cat.any(1)].astype(np.float64)
    def state(self):return dict(names=self.names,cat=self.cat,num=self.num,center=self.center.tolist(),scale=self.scale.tolist(),levels=self.levels)
    @classmethod
    def restore(cls,s):
        p=cls.__new__(cls);p.__dict__.update(s);p.center=np.asarray(p.center);p.scale=np.asarray(p.scale);return p
def group_sort(x):
    return x.reshape(len(x),-1,2).sort(dim=-1).values.reshape_as(x)
class Net(nn.Module):
    def __init__(self,width,arm):
        super().__init__();self.layers=nn.ModuleList([nn.Linear(width,64,dtype=torch.float64),nn.Linear(64,64,dtype=torch.float64),nn.Linear(64,64,dtype=torch.float64),nn.Linear(64,1,dtype=torch.float64)])
        for layer in self.layers:nn.init.zeros_(layer.bias)
        # Both arms have exactly the same feasible initial function.
        self.project(True)
    def forward(self,x):
        for layer in self.layers[:-1]:x=group_sort(layer(x))
        return self.layers[-1](x)[:,0]
    def project(self,apply):
        pre=[];post=[];deltas=[]
        with torch.no_grad():
            for layer in self.layers:
                u,s,vh=torch.linalg.svd(layer.weight,full_matrices=False);rebuilt=(u*s.clamp(max=1.))@vh
                pre.append(float(s.max()));deltas.append(float((rebuilt-layer.weight).norm()) if apply else 0.)
                if apply:layer.weight.copy_(rebuilt)
                post.append(float(torch.linalg.matrix_norm(layer.weight,ord=2)))
        if not np.isfinite(pre+post+deltas).all():raise FloatingPointError('Finite operator projection')
        if apply and max(post)>1+1e-10:raise FloatingPointError('Whole-function operator constraint')
        return dict(pre_operator_norms=pre,post_operator_norms=post,projection_weight_motion=deltas,operator_product=float(np.prod(post)))
    def sensitivity(self,z,scale):
        q=z[:32].detach().clone().requires_grad_(True)
        with torch.enable_grad():g=torch.autograd.grad(self(q).sum(),q)[0]
        n=g.norm(dim=1).detach()
        return dict(encoded_Jacobian_L2_max=float(n.max()),physical_encoded_Jacobian_L2_max_min=float(scale*n.max()),probe_rows=len(q))
def constraint_diagnostics(z,time,scale,seed):
    # Diagnostic only: no query labels, no effect on optimizer/clock/settings.
    ix=np.random.default_rng(seed).permutation(len(z))[:128];a=z.numpy()[ix];t=np.asarray(time)[ix]
    distance=np.sqrt(np.maximum(((a[:,None,:]-a[None,:,:])**2).sum(-1),0));excess=np.abs(t[:,None]-t[None,:])-scale*distance
    i,j=np.triu_indices(len(a),1);values=excess[i,j];order=np.argsort(values)[::-1];used=set();lower=0.;pairs=0
    for k in order:
        if values[k]<=0:break
        if int(i[k]) not in used and int(j[k]) not in used:used.update((int(i[k]),int(j[k])));lower+=float(values[k]);pairs+=1
    return dict(fit_probe_rows=len(ix),pair_violation_fraction=float((values>0).mean()) if len(values) else 0.,disjoint_pair_fit_MAE_lower_bound_min=lower/len(z),disjoint_pairs=pairs,scope='Feasible1-Lipschitz encoded regression with fixed ownfit MAD scale; subset lower bound, not noise floor or hyperparameter selection')
class Model:
    def __init__(self,c,prep,center=0.,scale=1.,net=None):self.c=c;self.prep=prep;self.center=center;self.scale=scale;self.net=net
    def raw_time(self,x):
        with torch.no_grad():return (self.center+self.scale*self.net(torch.from_numpy(self.prep.transform(x)))).numpy()
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Positive matched parent')
        if self.net is not None:
            raw=self.raw_time(x)
            if not np.isfinite(raw).all():raise FloatingPointError('Serving finiteTime')
            p[:,1]=np.maximum(raw,1e-6)
        return p
    def save(self,path):torch.save(dict(schema='spectral_groupsort_v1',c=self.c,prep=self.prep.state(),center=self.center,scale=self.scale,weights=None if self.net is None else self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        guard();s=torch.load(path,map_location='cpu',weights_only=True)
        if s['schema']!='spectral_groupsort_v1' or any(s['c'][k]!=v for k,v in FIXED.items()):raise ValueError('Frozen schema')
        prep=Prep.restore(s['prep']);net=None
        if s['weights'] is not None:
            net=Net(len(prep.num)+len(prep.levels)+1,s['c']['arm']);net.load_state_dict(s['weights']);net.eval()
        return cls(s['c'],prep,s['center'],s['scale'],net)
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR refit')
    if set(config)-{'arm'} or config.get('arm','spectral_projected') not in ('unconstrained','spectral_projected'):raise ValueError('Fixed whole-function pair')
    c={**FIXED,'arm':config.get('arm','spectral_projected')};x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<2 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive fit targets')
    if selected_settings is not None:
        if any(selected_settings[k]!=v for k,v in c.items()) or not 0<=selected_settings['epochs']<=1025:raise ValueError('Frozen ownfit settings')
        budget=int(selected_settings['epochs'])
    else:
        if np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Inner labels')
        budget=1025
    prep=Prep(x,list(names));z=torch.from_numpy(prep.transform(x));center=float(np.median(y[:,1]));scale=max(float(np.median(abs(y[:,1]-center))),1e-6)
    model=Model(c,prep,center,scale);full=None;chosen=0;best=float('inf');actual_updates=0;gradient_norms=[]
    curves=[dict(epoch=0,fit_time_mae_min=float(abs(np.asarray(parent)[:,1]-y[:,1]).mean()))]
    if selection_y is not None:best=float(abs(np.asarray(query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());curves[0]['selection_time_mae_min']=best
    constraint=constraint_diagnostics(z,y[:,1],scale,int(seed))
    if budget:
        torch.manual_seed(int(seed));net=Net(z.shape[1],c['arm']);initial=copy.deepcopy(net.state_dict());optimizer=torch.optim.Adam(net.parameters(),lr=.001);truth=torch.from_numpy(y[:,1]);work=Model(c,prep,center,scale,net)
        for epoch in range(1,budget+1):
            guard(callback)
            if epoch>1:
                optimizer.zero_grad();raw=center+scale*net(z);loss=(raw.clamp(min=1e-6)-truth).abs().mean()/scale
                if not bool(torch.isfinite(loss)):raise FloatingPointError('Finite objective')
                loss.backward();g=float(nn.utils.clip_grad_norm_(net.parameters(),5.))
                if not np.isfinite(g):raise FloatingPointError('Finite gradient')
                gradient_norms.append(g);optimizer.step();stat=net.project(c['arm']=='spectral_projected');actual_updates=epoch-1
            else:stat=net.project(False)
            with torch.no_grad():
                raw=center+scale*net(z);row=dict(epoch=epoch,optimizer_updates=max(epoch-1,0),fit_time_mae_min=float((raw.clamp(min=1e-6)-truth).abs().mean()),fit_prefloor_min=float(raw.min()),fit_floor_count=int((raw<1e-6).sum()),weight_motion_L2=float(sum((v-initial[k]).square().sum() for k,v in net.state_dict().items()).sqrt()),**stat)
            if epoch in (1,2,budget) or (epoch-1)%64==0:row.update(net.sensitivity(z,scale))
            if selection_y is not None:
                metric=float(abs(work.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
                if metric<best-1e-10:best=metric;chosen=epoch;model=copy.deepcopy(work)
            else:chosen=epoch;model=work
            curves.append(row)
        full=copy.deepcopy(work)
    diagnostics=dict(fit_rows=len(x),optimizer_updates=actual_updates,learned_models_initialized=int(bool(budget)),projection_steps=actual_updates if c['arm']=='spectral_projected' else 0,projection_SVD_rounds=actual_updates+2*int(bool(budget)),learning_operator_SVD_solves=8*(actual_updates+2*int(bool(budget))),total_preclip_gradient_norms=gradient_norms,fit_constraint_diagnostic=constraint,raw_prep_width=z.shape[1],total_trainable_params=0 if not budget else sum(p.numel() for p in full.net.parameters()),physical_encoded_Lipschitz_upper_bound_min=scale if c['arm']=='spectral_projected' else None,bound_scope='Encoded input Euclidean distance, frozen ownfit prep; not global raw physical categorical sensitivity',query_labels_in_fit=False,query_features_in_fit=False,Iron_serving_unchanged=True,parent_Time_in_training=False,fit_only_supervision=True,cap_exhausted=actual_updates==1024,convergence_proved=False,full_author_reproduction=False,objective='Positive-clipped physical hard Time L1 / ownfit MAD; no auxiliary penalties')
    return dict(model=model,learned_model=full,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=diagnostics)
