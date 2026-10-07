"""FIT-only converged smooth-absolute conditional heads and first-order IFT.

This changes the conditional estimator, not MAML's inner steps or its radius.
All head coefficients (including the intercept) are penalized. The stopped
feature control is trained only by the matched reconstruction auxiliary.
"""
import hashlib
import numpy as np
import torch
from torch import nn
from common import metric
from whole_model import Net, Preprocessor, state_hash
from robust_primitive import Robust, solve, objective
torch.set_num_threads(1)

def configs():
    return [dict(id=f'B_{origin}_{mode}',method='robust_conditional',line='robust_conditional',
        origin=origin,mechanism=mode,max_steps=120,checkpoints=[0,20,40,80,120],
        lr=.001,weight_decay=.0001,ridge=.01,delta=.01,auxiliary_weight=.01)
        for origin in ('time','dual','direct')
        for mode in ('l2','robust_stop_features','robust_implicit','robust_implicit_pc')]

def conditional(phi,target,mode,ridge,delta,training):
    p=phi.double();t=target.double();n=len(p)
    if mode=='l2':
        a=p.T@p/n+ridge*torch.eye(p.shape[1],dtype=p.dtype)
        w=torch.linalg.solve(a,p.T@t/n)
        diag=dict(stationarity=float((a@w-p.T@t/n).detach().abs().max()),
                  iterations=0,accepted=0,estimator='regularized_squared')
        prediction=p@w
    else:
        # Verify stationarity before using IFT. No differentiable Newton unroll
        # and no second-order derivative through this custom first-order layer.
        if mode=='robust_stop_features' or not training:
            with torch.no_grad():w,diag=solve(p.detach(),t.detach(),ridge,delta)
        else:
            w=Robust.apply(p,t,ridge,delta)
            with torch.no_grad():
                e=p.detach()@w.detach()-t.detach()
                g=p.detach().T@(e/torch.sqrt(e.square()+delta*delta))/n+ridge*w.detach()
            diag=dict(stationarity=float(g.abs().max()),iterations=None,accepted=None)
        if diag['stationarity']>1e-9:raise ValueError('Nonstationary head cannot be used')
        diag=dict(diag,estimator='regularized_smooth_absolute')
        prediction=(p.detach() if mode=='robust_stop_features' else p)@w
    if not torch.isfinite(w).all() or not torch.isfinite(prediction).all():
        raise ValueError('Conditional head finite state')
    return w,prediction,diag

class Model:
    def __init__(self,config):self.config=dict(config)
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids).copy(),np.asarray(query_ids).copy()
        if len(set(f.tolist()))!=len(f) or len(set(q.tolist()))!=len(q) or set(f.tolist())&set(q.tolist()):
            raise ValueError('Actual FIT/query IDs')
        self.fit_ids,self.query_ids=f,q
    def decode(self,x,value):
        v=np.asarray(value,float);origin=self.config['origin']
        if origin in ('time','dual'):
            p=np.asarray(x,float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal own-FIT OOF parent')
            if origin=='time':p[:,1]=np.maximum(p[:,1]+v[:,0]*self.unit[1],1e-6)
            else:p=np.maximum(p+v*self.unit,1e-6)
            return p
        return np.maximum(v*self.unit,1e-6)
    def basis(self,x,diagnostics=False):
        z,cat=self.pre.transform(x);pieces=[];aux=[];events=[]
        for start in range(0,len(x),128):
            p,a,d=self.net(z[start:start+128],cat[start:start+128],
                self.config['mechanism'].endswith('_pc'))
            pieces.append(p);aux.append(a*len(p));events.append(d)
        phi=torch.cat(pieces)
        if not diagnostics:return phi
        return phi,sum(aux)/len(x),events
    def predict(self,x):
        self.net.eval()
        if self.steps==0 and self.config['origin']!='direct':
            return self.decode(x,np.zeros((len(x),self.outputs)))
        with torch.no_grad():p=self.basis(x).double()@self.coefficients
        return self.decode(x,p.numpy())
    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x,y=np.asarray(x,float),np.asarray(y,float);c=self.config
        if not hasattr(self,'fit_ids') or len(self.fit_ids)!=len(x):raise ValueError('IDs required')
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():
            raise ValueError('Official FIT')
        self.pre=Preprocessor().fit(x);self.unit=y.mean(0);self.outputs=1 if c['origin']=='time' else 2
        if c['origin']=='time':target=(y[:,1:2]-x[:,23:24])/self.unit[1]
        elif c['origin']=='dual':target=(y-x[:,22:24])/self.unit
        else:target=y/self.unit
        if not np.isfinite(target).all():raise ValueError('FIT OOF residual')
        order=np.argsort(self.fit_ids,kind='stable');x,y,target=x[order],y[order],target[order]
        self.memory_ids=self.fit_ids[order];self.memory_x=x.copy();self.memory_target=target.copy()
        ty=torch.tensor(target,dtype=torch.float64);torch.manual_seed(seed)
        self.net=Net(len(self.pre.categories));self.steps=0
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        self.initial_parameter_sha256=state_hash(initial)
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen checkpoint')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        curves=[];events=[];best=-float('inf');chosen=0;selected=initial;bestcoef=None
        def inspect(step):
            nonlocal best,chosen,selected,bestcoef
            self.net.eval()
            with torch.no_grad():
                phi,a,diagnostics=self.basis(x,True)
                w,fp,diag=conditional(phi,ty,c['mechanism'],c['ridge'],c['delta'],False)
            self.coefficients=w.detach();self.steps=step
            p=self.decode(x,fp.numpy());active=p if step or c['origin']=='direct' else x[:,22:24]
            row=dict(step=step,training=metric(y,active),conditional_head_training=metric(y,p),
                all_FIT_rows_in_support=len(x),end_to_end_independent_validation=False,
                head_stationarity=diag['stationarity'],head_Newton_iterations=diag['iterations'],
                head_RMS=float(w.square().mean().sqrt()),estimator=diag['estimator'],
                initialization_sha256=self.initial_parameter_sha256,
                parameter_sha256=state_hash(self.net.state_dict()),preprocessing_sha256=self.pre.digest(),
                floor_fraction=float(np.mean(p<=1e-6)),
                energy_before=float(np.mean([d['energy_before'] for d in diagnostics])),
                energy_after=float(np.mean([d['energy_after'] for d in diagnostics])))
            if fixed is None and selection is not None:
                row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]))
                score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:
                best=score;chosen=step
                selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}
                bestcoef=w.detach().clone()
        inspect(0)
        opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        for step in range(1,budget+1):
            self.net.train();opt.zero_grad(set_to_none=True)
            phi,aux,diagnostics=self.basis(x,True)
            w,fp,diag=conditional(phi,ty,c['mechanism'],c['ridge'],c['delta'],True)
            mae=(fp-ty).abs().mean();loss=mae+c['auxiliary_weight']*aux
            if not torch.isfinite(loss):raise ValueError('FIT objective')
            loss.backward()
            def grad(prefix):
                g=[p.grad.flatten() for n,p in self.net.named_parameters()
                    if n.startswith(prefix) and p.grad is not None]
                return float(torch.cat(g).norm()) if g else 0.
            gn=grad('blocks');ng=grad('numeric');dg=grad('decoder')
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):
                raise ValueError('Nonfinite IFT gradient')
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step()
            events.append(dict(step=step,FIT_only=True,rows=len(x),support_rows=len(x),
                FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),
                estimator=diag['estimator'],head_stationarity=diag['stationarity'],
                supervised_feature_gradient_stopped=c['mechanism']=='robust_stop_features',
                implicit_gradient=c['mechanism'].startswith('robust_implicit'),
                attention_gradient_norm=gn,numeric_gradient_norm=ng,decoder_gradient_norm=dg,
                head_RMS=float(w.detach().square().mean().sqrt()),
                conditional_function_RMS=float(fp.detach().square().mean().sqrt()),
                energy_before=float(np.mean([d['energy_before'] for d in diagnostics])),
                energy_after=float(np.mean([d['energy_after'] for d in diagnostics])),
                representation_sha256=hashlib.sha256(phi.detach().numpy().tobytes()).hexdigest()))
            if step in checkpoints or step==budget:inspect(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen;self.coefficients=bestcoef
        return dict(steps=chosen,parameters=sum(p.numel() for p in self.net.parameters()),
                    curves=curves,stage_events=events)

def create(config):return Model(config)
