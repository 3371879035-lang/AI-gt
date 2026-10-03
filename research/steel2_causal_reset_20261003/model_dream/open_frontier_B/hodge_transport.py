"""Cold complete-graph potential projection versus raw reciprocal response field."""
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

DEFAULTS=dict(arm='potential',width=32,max_epochs=120,patience=25,batch_size=64,lr=.001,weight_decay=.001,anchors=64,component_scale=.25,linear_ridge=.01)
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



class ImplicitMedian(torch.autograd.Function):
    @staticmethod
    def forward(ctx,locations,scale,prob):
        if not torch.isfinite(prob).all() or (prob<0).any() or not torch.allclose(prob.sum(1),torch.ones(len(prob),dtype=prob.dtype),atol=1e-5):raise ValueError('Invalid probability')
        lo=(locations-24*scale).min(1,keepdim=True).values;hi=(locations+24*scale).max(1,keepdim=True).values
        for _ in range(40):
            mid=(lo+hi)/2;less=(prob*torch.sigmoid((mid-locations)/scale)).sum(1,keepdim=True)<.5
            lo=torch.where(less,mid,lo);hi=torch.where(less,hi,mid)
        q=(lo+hi)/2;ctx.save_for_backward(q,locations,scale,prob);return q[:,0]
    @staticmethod
    def backward(ctx,gradient):
        q,loc,s,p=ctx.saved_tensors;d=(q-loc)/s;cdf=torch.sigmoid(d);density=cdf*(1-cdf)/s
        total=(p*density).sum(1,keepdim=True).clamp_min(1e-7);g=gradient[:,None]/total
        return g*p*density,g*p*d*density,-g*cdf

def median(loc,s,p):return ImplicitMedian.apply(loc,s,p)

def project_field(field):
    if field.ndim!=2 or field.shape[0]!=field.shape[1]:raise ValueError('Square anchor field')
    u=field.mean(1);u=u-u.mean();return u,u[:,None]-u[None,:]

def landmarks(z,count):
    count=min(count,len(z));chosen=[int(np.argmin(((z-z.mean(0))**2).sum(1)))];distance=np.full(len(z),np.inf)
    while len(chosen)<count:
        distance=np.minimum(distance,((z-z[chosen[-1]])**2).sum(1));distance[chosen]=-1;chosen.append(int(np.argmax(distance)))
    return np.asarray(chosen,dtype=int)

class Net(nn.Module):
    def __init__(self,d,c,linear):
        super().__init__();self.c=c;self.linear=nn.Parameter(torch.tensor(linear,dtype=torch.float32))
        self.body=nn.Sequential(nn.Linear(3*d,c['width']),nn.Tanh(),nn.Linear(c['width'],1))
        nn.init.zeros_(self.body[-1].weight);nn.init.zeros_(self.body[-1].bias)
    def raw(self,a,b):
        difference=a-b;symmetric=torch.cat(((a+b)/2,a*b),-1)
        return (difference*self.linear).sum(-1)+self.body(torch.cat((difference,symmetric),-1)).squeeze(-1)
    def transport(self,a,b):
        direct=self.raw(a,b);reverse=self.raw(b,a)
        return .5*(direct-reverse)
    def anchor_potential(self,memory):
        k=len(memory);a=memory[:,None,:].expand(-1,k,-1);b=memory[None,:,:].expand(k,-1,-1);field=self.transport(a,b)
        # Complete uniform graph: L=kI-11', zero-gauge least-squares potential.
        potential,_=project_field(field);return potential,field
    def location_transport(self,q,memory):
        a=q[:,None,:].expand(-1,len(memory),-1);b=memory[None,:,:].expand(len(q),-1,-1);raw=self.transport(a,b)
        if self.c['arm']=='raw':return raw
        potential,_=self.anchor_potential(memory);query_potential=(raw+potential[None,:]).mean(1)
        return query_potential[:,None]-potential[None,:]
    def forward(self,q,memory,labels,exclude=None):
        locations=labels[None,:]+self.location_transport(q,memory);p=torch.ones_like(locations)
        if exclude is not None:p=p.masked_fill(torch.arange(len(memory))[None,:]==exclude[:,None],0)
        if (p.sum(1)==0).any():raise ValueError('No nonself support')
        p=p/p.sum(1,keepdim=True);pred=median(locations,torch.full_like(locations,self.c['component_scale']),p)
        return pred,p,locations

class Model:
    def __init__(self,prep,net,c,memory,labels,center,scale,anchor_idx,initial_linear):self.prep=prep;self.net=net;self.c=c;self.memory=memory;self.labels=labels;self.center=float(center);self.scale=float(scale);self.anchor_idx=anchor_idx;self.initial_linear=initial_linear
    def transform(self,x):return self.prep.transform(x).reshape(len(x),-1)
    def predict(self,x,parent,exclude=None):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid parent')
        z=self.transform(x);self.net.eval();m=torch.from_numpy(self.memory);labels=torch.from_numpy(self.labels)
        with torch.no_grad():
            for start in range(0,len(x),64):
                guard();q=slice(start,start+64);ex=None if exclude is None else torch.tensor(exclude[q],dtype=torch.long)
                pred,_,_=self.net(torch.from_numpy(z[q]),m,labels,ex);p[q,1]=np.maximum(self.center+self.scale*pred.numpy(),1e-6)
        return p
    def diagnostics(self,x):
        z=self.transform(x);self.net.eval();res=[];density=[];spread=[];outside=[]
        with torch.no_grad():
            for start in range(0,len(x),64):
                guard();pred,p,loc=self.net(torch.from_numpy(z[start:start+64]),torch.from_numpy(self.memory),torch.from_numpy(self.labels));f=torch.sigmoid((pred[:,None]-loc)/self.c['component_scale']);res.extend(((p*f).sum(1)-.5).abs().tolist());density.extend((p*f*(1-f)/self.c['component_scale']).sum(1).tolist());spread.extend((loc.std(1)*self.scale).tolist());outside.extend(((pred<self.labels.min())|(pred>self.labels.max())).tolist())
            n=min(len(z),64);a=torch.from_numpy(z[:n]);b=torch.from_numpy(self.memory[:n]);a=a[:len(b)];direct=self.net.transport(a,b);reverse=self.net.transport(b,a);selfvalue=self.net.transport(a,a)
            # Fixed three-anchor cycles diagnose integrability; no cycle loss.
            m=torch.from_numpy(self.memory);cycles=self.net.transport(m,torch.roll(m,1,0))+self.net.transport(torch.roll(m,1,0),torch.roll(m,2,0))+self.net.transport(torch.roll(m,2,0),m)
            u,field=self.net.anchor_potential(m);projected=u[:,None]-u[None,:]
            # Explicit adjacent triplets for cycle closure, not row-wise rolling sums.
            j=torch.arange(len(u));j1=(j+1)%len(u);j2=(j+2)%len(u);cycle=projected[j,j1]+projected[j1,j2]+projected[j2,j]
            residual=field-projected;divergence=residual.sum(1)
        return dict(projected_cycle_max_min=float(cycle.abs().max()*self.scale),potential_gauge_abs=float(u.mean().abs()),discarded_cycle_component_rms_min=float(residual.square().mean().sqrt()*self.scale),projection_normal_equation_residual=float(divergence.abs().max()),anchor_rows=len(self.memory),max_CDF_residual=float(max(res,default=0)),minimum_median_density=float(min(density,default=0)),density_floor_fraction=float(np.mean(np.asarray(density)<1e-7)),transported_support_spread_min=float(np.mean(spread)),fraction_beyond_original_anchor_Time_range=float(np.mean(outside)),max_reciprocity_error_min=float((direct+reverse).abs().max()*self.scale),max_self_transport_min=float(selfvalue.abs().max()*self.scale),mean_three_cycle_error_min=float(cycles.abs().mean()*self.scale),linear_coefficient_motion=float(np.linalg.norm(self.net.linear.detach().numpy()-self.initial_linear)))
    def save(self,path):
        guard();torch.save(dict(prep=self.prep.__dict__,state=self.net.state_dict(),config=self.c,memory=self.memory,labels=self.labels,center=self.center,scale=self.scale,anchor_idx=self.anchor_idx,initial_linear=self.initial_linear),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=Net(prep.fields*prep.width,v['config'],v['initial_linear']);net.load_state_dict(v['state']);return cls(prep,net,v['config'],v['memory'],v['labels'],v['center'],v['scale'],v['anchor_idx'],v['initial_linear'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR fixed refit')
    import numbers
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    if isinstance(seed,bool) or not isinstance(seed,numbers.Integral) or not 0<=seed<=2**63-1:raise ValueError('Integer seed required')
    c={**DEFAULTS,**config};guard(callback)
    for key,limit in (('width',32),('max_epochs',120),('patience',25),('batch_size',64),('anchors',64)):
        v=c[key]
        if isinstance(v,bool) or not isinstance(v,numbers.Integral) or not (0 if key=='max_epochs' else 1)<=v<=limit:raise ValueError('Finite integral budget '+key)
    for key in ('lr','weight_decay','component_scale','linear_ridge'):
        if not np.isfinite(c[key]) or c[key]!=DEFAULTS[key]:raise ValueError('Declared fixed recipe '+key)
    if c['arm'] not in ('raw','potential'):raise ValueError('Unknown arm')
    if selected_settings is not None:
        if set(selected_settings)!=set(DEFAULTS)|{'epochs'}:raise ValueError('Unexpected refit setting')
        if isinstance(selected_settings['epochs'],bool) or not isinstance(selected_settings['epochs'],numbers.Integral):raise ValueError('Integral selected stage required')
        if any(c[k]!=selected_settings[k] for k in DEFAULTS):raise ValueError('Refit recipe differs')
        if not 0<=int(selected_settings['epochs'])<=c['max_epochs']:raise ValueError('Bad epoch')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<2 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Invalid fit')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Invalid inner labels')
    torch.manual_seed(int(seed));rng=np.random.default_rng(int(seed));prep=Prep(x,names);z=prep.transform(x).reshape(len(x),-1)
    center=float(np.median(y[:,1]));scale=max(float(np.std(y[:,1])),1e-3);labels=((y[:,1]-center)/scale).astype(np.float32)
    centered=z-z.mean(0);target=labels-labels.mean();linear=np.linalg.solve(centered.T.astype(float)@centered+c['linear_ridge']*np.eye(z.shape[1]),centered.T.astype(float)@target)
    anchors=landmarks(z,c['anchors']);positions=np.full(len(x),-1,dtype=int);positions[anchors]=np.arange(len(anchors))
    net=Net(z.shape[1],c,linear);model=Model(prep,net,c,z[anchors],labels[anchors],center,scale,anchors,linear);tx=torch.from_numpy(z);tm=torch.from_numpy(model.memory);tl=torch.from_numpy(model.labels);truth=torch.tensor(y[:,1],dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);budget=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs'])
    curves=[];best=float('inf');chosen=0;stale=0;state=copy.deepcopy(net.state_dict())
    for epoch in range(budget+1):
        guard(callback);train=model.predict(x,parent,exclude=positions);row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(train[:,1]-y[:,1]).mean()),fit_self_support_labels_excluded=True)
        if selection_y is not None:
            value=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=value
            if value<best-1e-10:best=value;chosen=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=c['patience']):break
        order=rng.permutation(len(x));net.train()
        for start in range(0,len(x),c['batch_size']):
            guard(callback);idx=order[start:start+c['batch_size']];opt.zero_grad();pred,_,_=net(tx[idx],tm,tl,torch.tensor(positions[idx],dtype=torch.long));physical=(center+scale*pred).clamp_min(1e-6);loss=(physical-truth[idx]).abs().mean()/float(y[:,1].mean())
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            guard(callback);loss.backward();guard(callback);nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();guard(callback)
    if selection_y is not None:net.load_state_dict(state)
    else:chosen=budget
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent,exclude=positions),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics={**model.diagnostics(query_x),'origin':'cold graph potential projection','fit_only_anchor_pool':True,'anchor_idx':anchors.tolist(),'fit_self_support_labels_excluded':True,'query_labels_in_fit':False,'parent_Time_used':False,'target_units':dict(Iron='t',Time='min'),'same_train_serving_function':True})
