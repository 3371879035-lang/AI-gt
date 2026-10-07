"""Fit-local constructive neural residual learning, not a full GrowNet clone.

Sequential shallow modules learn residuals in the chosen response coordinate;
then all active modules learn the physical Time loss together. No new labels,
external weights, pseudo-time, RL or query-labelled teachers. A flat control
has the identical final graph and initialized weights, active from epoch one.
"""
import copy
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor, threads

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')
DEFAULTS=dict(backbone='mlp',training='constructive',link='log',origin='direct',
 n_bins=4,width=32,stages=6,warm_epochs=12,corrective_epochs=12,
 lr=.002,weight_decay=.001,batch_size=128,max_epochs=144,patience=36)

def columns(prep):
    g=prep.n_bins+1; selected=[]; sizes=[]; linear=[]
    for i,j in enumerate(prep.num_indices):
        if prep.names[j] in TIME_FIELDS:
            linear.append(len(selected)); selected.extend(range(i*g,(i+1)*g));sizes.append(g)
    # spout_no is a nominal packet, never a numeric position or timeline.
    linear.extend(range(len(selected),len(selected)+prep.output_dim-21*g))
    sizes.append(prep.output_dim-21*g);selected.extend(range(21*g,prep.output_dim))
    return selected,sizes,linear

class WeakModule(nn.Module):
    def __init__(self,d,sizes,c):
        super().__init__();w=c['width'];self.c=c;self.sizes=sizes
        if c['backbone']=='mlp':
            self.body=nn.Sequential(nn.Linear(d+w,w),nn.GELU(),nn.Linear(w,w),nn.GELU())
        else:
            self.maps=nn.ModuleList([nn.Linear(s,w) for s in sizes]);self.previous=nn.Linear(w,w)
            self.ids=nn.Parameter(torch.randn(1,len(sizes)+1,w)*.02)
            self.norm=nn.LayerNorm(w);self.att=nn.MultiheadAttention(w,2,batch_first=True)
            self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))
        self.head=nn.Linear(w,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x,previous):
        if self.c['backbone']=='mlp':h=self.body(torch.cat((x,previous),1))
        else:
            fields=x.split(self.sizes,dim=1)
            t=torch.stack([m(f) for m,f in zip(self.maps,fields)]+[self.previous(previous)],1)+self.ids
            q=self.norm(t);t=t+self.att(q,q,q,need_weights=False)[0]
            h=self.ff(self.norm(t.mean(1)))+t.mean(1)
        return self.head(h)[:,0],h

class Cascade(nn.Module):
    def __init__(self,d,sizes,linear,c,base,seed):
        super().__init__();self.c=c;self.linear=linear;self.base=nn.Parameter(torch.as_tensor(base,dtype=torch.float32))
        modules=[]
        for stage in range(c['stages']):
            # Independent deterministic module initialization, equal in the
            # flat and constructive controls. No trained deployment weights.
            with torch.random.fork_rng():
                torch.manual_seed(int(seed)+1009*stage);modules.append(WeakModule(d,sizes,c))
        self.modules_list=nn.ModuleList(modules)
        self.active=c['stages'] if c['training']=='flat' else 0
    def base_design(self,x):return torch.cat((torch.ones((len(x),1),dtype=x.dtype),x[:,self.linear]),1)
    def prefix(self,x,count):
        value=self.base_design(x)@self.base;hidden=torch.zeros((len(x),self.c['width']),dtype=x.dtype)
        for module in self.modules_list[:count]:
            delta,hidden=module(x,hidden);value=value+delta
        return value,hidden
    def forward(self,x):return self.prefix(x,self.active)[0]

class CascadeModel:
    def __init__(self,c,prep,center,scale,net,seed):
        self.config=c;self.prep=prep;self.center=center;self.scale=scale;self.net=net;self.seed=seed
        self.selected_columns,self.sizes,self.linear=columns(prep)
    def encoded(self,x):return torch.from_numpy(self.prep.transform(x)[:,self.selected_columns])
    def physical(self,value,parent_time):
        transformed=self.center+self.scale*value
        if self.config['link']=='log':return transformed.clamp(-10,12).exp()
        return transformed+parent_time if self.config['origin']=='residual' else transformed
    def predict(self,x,parent=None):
        threads();parent=np.asarray(parent,float)
        if parent.shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Finite matched Nx2 parent required')
        self.net.eval();out=parent.copy();values=[];tx=self.encoded(x)
        with torch.no_grad():
            for start in range(0,len(x),128):
                pt=torch.as_tensor(parent[start:start+128,1],dtype=torch.float32)
                value=self.net(tx[start:start+128])
                if self.config['origin']=='residual':
                    # Do not round the lawful frozen parent to float32. Exact
                    # zero correction must remain an exact parent identity.
                    values.append(self.center+self.scale*value.numpy().astype(float)+parent[start:start+128,1])
                else:values.append(self.physical(value,pt).numpy().astype(float))
        out[:,1]=np.concatenate(values) if values else np.empty(0)
        return out
    def save(self,path):
        torch.save(dict(config=self.config,prep=self.prep.__dict__,center=self.center,scale=self.scale,
          seed=self.seed,base=self.net.base.detach(),active=self.net.active,state=self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v.pop('prep'))
        selected,sizes,linear=columns(prep)
        net=Cascade(len(selected),sizes,linear,v['config'],v.pop('base'),v['seed'])
        net.active=v.pop('active');net.load_state_dict(v.pop('state'))
        return cls(prep=prep,net=net,c=v.pop('config'),**v)

def schedule(epoch,c):
    if c['training']=='flat':return c['stages'],'joint'
    if epoch==0:return 0,'base'
    span=c['warm_epochs']+c['corrective_epochs'];stage=(epoch-1)//span
    return stage+1,'warm' if (epoch-1)%span<c['warm_epochs'] else 'joint'

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
 selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection OR fixed refit, never both')
    c={**DEFAULTS,**config}
    if c['backbone'] not in ('mlp','attention') or c['training'] not in ('constructive','flat') or c['link'] not in ('log','physical') or c['origin'] not in ('direct','residual'):
        raise ValueError('Unknown constructive mechanism')
    if c['origin']=='residual' and c['link']!='physical':raise ValueError('Residual is physical Time, not logarithm of residual')
    if any(c[k]!=DEFAULTS[k] for k in ('width','stages','warm_epochs','corrective_epochs','n_bins')):raise ValueError('No capacity/step grid')
    if not 1<=int(c['max_epochs'])<=144 or not 1<=int(c['patience'])<=36:raise ValueError('Undeclared budget')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(v).all() for v in (y,parent,query_parent)) or (y<=0).any():
        raise ValueError('Invalid positive fit domain or parent')
    if selection_y is None:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Refit recipe changed')
        epochs=int(selected_settings['epochs'])
        if not 0<=epochs<=c['max_epochs']:raise ValueError('Invalid fixed epoch')
    else:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Invalid inner labels')
        epochs=int(c['max_epochs'])
    torch.manual_seed(int(seed));rng=np.random.default_rng(seed)
    prep=Preprocessor(x,names,c['n_bins']);selected,sizes,linear=columns(prep)
    tx=torch.from_numpy(prep.transform(x)[:,selected])
    target=y[:,1]-parent[:,1] if c['origin']=='residual' else y[:,1]
    coordinate=np.log(target) if c['link']=='log' else target
    center=0. if c['origin']=='residual' else float(np.median(coordinate))
    scale=max(float(coordinate.std()),1e-4);normalized=(coordinate-center)/scale
    design=np.c_[np.ones(len(tx)),tx.numpy()[:,linear]]
    penalty=np.eye(design.shape[1]);penalty[0,0]=0
    # Fit-local linear initialization is merely a modeling start, not a
    # physics equation or a post-query calibration. Residual epoch0=parent.
    base=np.zeros(design.shape[1]) if c['origin']=='residual' else np.linalg.solve(design.T@design+.1*penalty+1e-8*np.eye(len(penalty)),design.T@normalized)
    net=Cascade(len(selected),sizes,linear,c,base,seed);model=CascadeModel(c,prep,center,scale,net,seed)
    ty=torch.tensor(normalized,dtype=torch.float32);physical_y=torch.tensor(y[:,1],dtype=torch.float32)
    parent_time=torch.tensor(parent[:,1],dtype=torch.float32);denom=max(float(y[:,1].mean()),1e-4)
    # Optimizers have different scopes. During warm fitting only the newest
    # learner changes; joint correction backpropagates through the cascade.
    joint=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    warm=[torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=c['weight_decay']) for m in net.modules_list]
    curves=[];best=float('inf');best_epoch=0;state=None;best_active=net.active;stale=0
    for epoch in range(epochs+1):
        if callback:callback()
        active,phase=schedule(epoch,c);net.active=active;losses=[]
        if epoch:
            net.train();order=rng.permutation(len(tx))
            for start in range(0,len(tx),c['batch_size']):
                ix=order[start:start+c['batch_size']];net.zero_grad(set_to_none=True)
                if phase=='warm':
                    with torch.no_grad():previous,hidden=net.prefix(tx[ix],active-1)
                    delta,_=net.modules_list[active-1](tx[ix],hidden)
                    loss=nn.functional.smooth_l1_loss(delta,ty[ix]-previous,beta=.1)
                    optimizer=warm[active-1];parameters=net.modules_list[active-1].parameters()
                else:
                    prediction=model.physical(net(tx[ix]),parent_time[ix])
                    error=prediction-physical_y[ix]
                    # Smooth physical absolute error (1 second smoothing),
                    # same fit denominator. Selection uses exact Time MAE.
                    loss=(torch.sqrt(error.square()+1.)-1.).mean()/denom
                    optimizer=joint;parameters=net.parameters()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite constructive objective')
                loss.backward();nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True);optimizer.step();losses.append(float(loss.detach()))
        fit=model.predict(x,parent)[:,1];row=dict(epoch=epoch,phase=phase,active_modules=active,
          fit_time_mae=float(np.abs(fit-y[:,1]).mean()),fit_rows=len(x),query_labels_used_for_fit=False)
        if losses:row['phase_training_loss']=float(np.mean(losses))
        if selection_y is not None:
            mae=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae']=mae
            if mae<best-1e-7:best=mae;best_epoch=epoch;state=copy.deepcopy(net.state_dict());best_active=active;stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state);net.active=best_active
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,
      'active_modules':net.active,'target_order':['Iron','Time'],'Iron_unchanged':True,
      'fit_local_start_rebuilt':True,'warm_only_newest_module':c['training']=='constructive',
      'joint_corrective_physical_loss':True,'previous_hidden_is_not_sample_time':True,
      'no_PC_in_this_branch':True,'full_GrowNet_or_Dream_RSI':False}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,curves=curves)
