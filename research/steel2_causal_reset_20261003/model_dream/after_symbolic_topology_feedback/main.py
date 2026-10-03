"""Cubic edge-function learning versus zero frozen first-layer splines."""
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
FIXED=dict(hidden=16,grid_intervals=5,spline_degree=3,max_epochs=121,learning_rate=.01)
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
def basis(x,knots,k=3):
    xx=x.unsqueeze(-1);b=((xx>=knots[:-1])&(xx<knots[1:])).to(x.dtype)
    for degree in range(1,k+1):
        n=b.shape[-1]-1
        left=(xx-knots[:n])/(knots[degree:degree+n]-knots[:n]);right=(knots[degree+1:degree+1+n]-xx)/(knots[degree+1:degree+1+n]-knots[1:1+n]);b=left*b[...,:n]+right*b[...,1:n+1]
    return b
class EdgeLayer(nn.Module):
    def __init__(self,inp,out,zero_splines=False):
        super().__init__();self.register_buffer('knots',torch.linspace(-2.2,2.2,12,dtype=torch.float64));self.base=nn.Parameter(torch.randn(inp,out,dtype=torch.float64)/np.sqrt(inp));self.coef=nn.Parameter(torch.zeros(inp,out,8,dtype=torch.float64) if zero_splines else .01*torch.randn(inp,out,8,dtype=torch.float64));self.bias=nn.Parameter(torch.zeros(out,dtype=torch.float64))
    def parts(self,x):return nn.functional.silu(x)@self.base,torch.einsum('nik,iok->no',basis(x,self.knots),self.coef)
    def forward(self,x):
        base,sp=self.parts(x);return base+sp+self.bias
class Net(nn.Module):
    def __init__(self,width,arm):
        super().__init__();self.first=EdgeLayer(width,16,True);self.last=EdgeLayer(16,1);self.first.coef.requires_grad_(arm=='learned_edges')
    def forward(self,x):return self.last(torch.tanh(self.first(x)/np.sqrt(x.shape[1])))[:,0]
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
    def save(self,path):torch.save(dict(schema='edge_spline_v1',c=self.c,prep=self.prep.state(),center=self.center,scale=self.scale,weights=None if self.net is None else self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        guard();s=torch.load(path,map_location='cpu',weights_only=True)
        if s['schema']!='edge_spline_v1' or any(s['c'][k]!=v for k,v in FIXED.items()):raise ValueError('Frozen schema')
        prep=Prep.restore(s['prep']);net=None
        if s['weights'] is not None:
            net=Net(len(prep.num)+len(prep.levels)+1,s['c']['arm']);net.load_state_dict(s['weights']);net.eval()
        return cls(s['c'],prep,s['center'],s['scale'],net)
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR refit')
    if set(config)-{'arm'} or config.get('arm','learned_edges') not in ('zero_edges','learned_edges'):raise ValueError('Fixed edge-function pair')
    c={**FIXED,'arm':config.get('arm','learned_edges')};x=np.asarray(x,float);y=np.asarray(y,float)
    if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive fit targets')
    if selected_settings is not None:
        if any(selected_settings[k]!=v for k,v in c.items()) or not 0<=selected_settings['epochs']<=121:raise ValueError('Frozen ownfit settings')
        budget=int(selected_settings['epochs'])
    else:
        if np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Inner labels')
        budget=121
    prep=Prep(x,list(names));z=torch.from_numpy(prep.transform(x));center=float(np.median(y[:,1]));scale=max(float(np.median(np.abs(y[:,1]-center))),1e-6);anchor=Model(c,prep,center,scale);model=anchor;full=None;chosen=0;best=float('inf');grad=[];curves=[dict(epoch=0,fit_time_mae_min=float(np.abs(np.asarray(parent)[:,1]-y[:,1]).mean()))]
    if selection_y is not None:best=float(np.abs(np.asarray(query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());curves[0]['selection_time_mae_min']=best
    if budget:
        torch.manual_seed(int(seed));net=Net(z.shape[1],c['arm']);initial=copy.deepcopy(net.state_dict());optimizer=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.01);truth=torch.from_numpy(y[:,1]);work=Model(c,prep,center,scale,net)
        for epoch in range(1,budget+1):
            guard(callback)
            # epoch1 is the identical cold function; epochs2..121 are120 updates.
            if epoch>1:
                optimizer.zero_grad();raw=center+scale*net(z);loss=(torch.clamp(raw,min=1e-6)-truth).abs().mean()/scale;loss.backward()
                g=0. if net.first.coef.grad is None else float(net.first.coef.grad.norm());grad.append(g);nn.utils.clip_grad_norm_(net.parameters(),5.);optimizer.step()
            with torch.no_grad():
                raw=center+scale*net(z);a,sp=net.first.parts(z);row=dict(epoch=epoch,optimizer_updates=max(epoch-1,0),fit_time_mae_min=float((torch.clamp(raw,min=1e-6)-truth).abs().mean()),first_spline_coef_delta=float((net.first.coef-initial['first.coef']).norm()),first_spline_contribution_RMS=float(sp.square().mean().sqrt()),first_base_delta=float((net.first.base-initial['first.base']).norm()),last_coef_delta=float((net.last.coef-initial['last.coef']).norm()),fit_prefloor_min=float(raw.min()),fit_floor_count=int((raw<1e-6).sum()))
            if selection_y is not None:
                metric=float(np.abs(work.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
                if metric<best-1e-10:best=metric;chosen=epoch;model=copy.deepcopy(work)
            else:chosen=epoch;model=work
            curves.append(row)
        full=copy.deepcopy(work)
    diagnostics=dict(fit_rows=len(x),optimizer_updates=max(budget-1,0),learned_models_initialized=int(bool(budget)),first_edge_gradient_norms=grad,fit_only_supervision=True,query_labels_in_fit=False,Iron_serving_unchanged=True,parent_Time_in_training=False,raw_prep_width=z.shape[1],first_spline_trainable=c['arm']=='learned_edges',first_spline_params=z.shape[1]*16*8,last_spline_params=16*8,total_trainable_params=0 if not budget else sum(p.numel() for p in full.net.parameters() if p.requires_grad),objective='Physical positive-clipped hardTime L1 / ownfit MAD; no auxiliary losses',full_author_reproduction=False)
    return dict(model=model,learned_model=full,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=diagnostics)
