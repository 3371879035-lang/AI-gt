"""Whole-FIT differentiable adaptation; conditional head deletion is not end-to-end honesty."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import hashlib
import numpy as np
import torch
from torch import nn
from common import metric
torch.set_num_threads(1)

def state_hash(state):
    h=hashlib.sha256()
    for name,v in sorted(state.items()):
        h.update(name.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def adapt(phi,target,ridge=.01):
    """Sum loss + n*ridge ||w||², including intercept; exact fixed-penalty deletion."""
    p,t=phi.double(),target.double();n=len(p)
    a=p.T@p+n*ridge*torch.eye(p.shape[1],dtype=p.dtype,device=p.device)
    w=torch.linalg.solve(a,p.T@t)
    fitted=p@w
    leverage=(p*torch.linalg.solve(a,p.T).T).sum(1)
    if not torch.isfinite(w).all() or bool((leverage>=1-1e-9).any()):
        raise ValueError('Invalid finite ridge deletion')
    deleted=(fitted-leverage[:,None]*t)/(1-leverage[:,None])
    return w,fitted,deleted,leverage

class Preprocessor:
    def fit(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():
            raise ValueError('Official raw22')
        self.center=a[:,:21].mean(0);self.scale=np.maximum(a[:,:21].std(0),1e-8)
        self.categories=np.unique(a[:,21]);return self
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():
            raise ValueError('Official raw22')
        z=torch.tensor((a[:,:21]-self.center)/self.scale,dtype=torch.float32)
        codes=np.full(len(a),len(self.categories),dtype=int)
        for i,c in enumerate(self.categories):codes[a[:,21]==c]=i
        cat=torch.nn.functional.one_hot(torch.tensor(codes),len(self.categories)+1).float()
        return z,cat
    def digest(self):
        return hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.categories.tobytes()).hexdigest()

class FeatureBlock(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(32)
        self.attention=nn.MultiheadAttention(32,4,dropout=0.,batch_first=True)
        self.ffnorm=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
    def forward(self,h):
        z=self.norm(h);h=h+self.attention(z,z,z,need_weights=True)[0]
        return h+self.ff(self.ffnorm(h))

class Net(nn.Module):
    def __init__(self,categories):
        super().__init__()
        self.numeric=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,32))
        self.category=nn.Linear(categories+1,32)
        self.field=nn.Parameter(torch.randn(8,32)*.02)
        self.cls=nn.Parameter(torch.randn(1,1,32)*.02)
        self.decoder=nn.Linear(32,3)
        self.blocks=nn.ModuleList([FeatureBlock(),FeatureBlock()])
        self.readout=nn.LayerNorm(32)
    def forward(self,z,cat,pc=False):
        groups=z.reshape(-1,7,3);h=self.numeric(groups)+self.field[None,:7]
        initial=h;energy0=.5*(self.decoder(h)-groups).square().sum(-1)
        aux=(self.decoder(h)-groups).square().mean()
        if pc:
            with torch.enable_grad():
                if not h.requires_grad:h=h.detach().requires_grad_(True)
                eta=.2/(1+self.decoder.weight.detach().square().sum())
                for _ in range(2):
                    h=h-eta*torch.autograd.grad(.5*(self.decoder(h)-groups).square().sum(),h,
                                               create_graph=self.training)[0]
        energy1=.5*(self.decoder(h)-groups).square().sum(-1)
        movement=float((h-initial).detach().square().mean().sqrt())
        h=torch.cat([self.cls.expand(len(z),-1,-1),h,
                     self.category(cat)[:,None]+self.field[None,7:]],1)
        for block in self.blocks:h=block(h)
        # Raw coordinates preserve linear functions; Transformer learns an additional basis.
        learned=self.readout(h[:,0])/np.sqrt(32)
        phi=torch.cat([torch.ones_like(z[:,:1]),z,cat,learned],1)
        return phi,aux,dict(energy_before=float(energy0.detach().mean()),
            energy_after=float(energy1.detach().mean()),
            PC_movement=movement,
            representation_sha256=hashlib.sha256(phi.detach().numpy().tobytes()).hexdigest())

def recommended_configs():
    return [dict(id=f'W_{origin}_{mode}',method='whole_support',line='whole_support',
            origin=origin,mechanism=mode,max_steps=1 if mode=='fixed_features' else 400,
            checkpoints=[0,1] if mode=='fixed_features' else [0,50,100,200,400],
            lr=.001,weight_decay=.0001,ridge=.01,auxiliary_weight=.01)
            for origin in ('time','dual','direct')
            for mode in ('fixed_features','fit_risk','deleted_risk','deleted_risk_pc')]

class Model:
    def __init__(self,config):self.config=dict(config)
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids).copy(),np.asarray(query_ids).copy()
        if len(set(f.tolist()))!=len(f) or len(set(q.tolist()))!=len(q) or set(f.tolist())&set(q.tolist()):
            raise ValueError('Actual FIT/query IDs')
        self.fit_ids,self.query_ids=f,q
    def decode(self,x,value):
        c=self.config;v=np.asarray(value,float)
        if c['origin'] in ('time','dual'):
            p=np.asarray(x,float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal own-FIT parent')
            if c['origin']=='time':p[:,1]=np.maximum(p[:,1]+v[:,0]*self.unit[1],1e-6)
            else:p=np.maximum(p+v*self.unit,1e-6)
            return p
        return np.maximum(v*self.unit,1e-6)
    def basis(self,x):
        z,cat=self.pre.transform(x);out=[]
        # Fixed chunks affect only computation: feature attention never joins different rows.
        for start in range(0,len(x),128):
            out.append(self.net(z[start:start+128],cat[start:start+128],
                                self.config['mechanism'].endswith('_pc'))[0])
        return torch.cat(out)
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
        if not np.isfinite(target).all():raise ValueError('Lawful FIT OOF residual')
        order=np.argsort(self.fit_ids,kind='stable');x,y,target=x[order],y[order],target[order]
        self.memory_ids=self.fit_ids[order];self.memory_x=x.copy()
        ty=torch.tensor(target,dtype=torch.float64);torch.manual_seed(seed)
        self.net=Net(len(self.pre.categories));self.steps=0
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        self.initial_parameter_sha256=state_hash(initial)
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen checkpoint')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        events=[];curves=[];best=-float('inf');chosen=0;selected=initial;bestcoef=None
        def inspect(step):
            nonlocal best,chosen,selected,bestcoef
            self.net.eval()
            with torch.no_grad():
                phi=self.basis(x);w,fitp,loo,lev=adapt(phi,ty,c['ridge'])
            self.coefficients=w.detach();self.steps=step
            p=self.decode(x,fitp.numpy());lp=self.decode(x,loo.numpy())
            active=p if step or c['origin']=='direct' else x[:,22:24]
            row=dict(step=step,training=metric(y,active),adapted_head_training=metric(y,p),
                conditional_head_deleted_training=metric(y,lp),
                all_FIT_rows_in_support=len(x),head_targets_deleted_analytically=True,
                end_to_end_independent_validation=False,leverage_max=float(lev.max()),
                leverage_mean=float(lev.mean()),head_RMS=float(w.square().mean().sqrt()),
                parameter_sha256=state_hash(self.net.state_dict()),preprocessing_sha256=self.pre.digest(),
                floor_fraction=float(np.mean(p<=1e-6)))
            if fixed is None and selection is not None:
                row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]))
                score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:
                best=score;chosen=step;selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}
                bestcoef=w.detach().clone()
        inspect(0)
        opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        for step in range(1,budget+1):
            self.net.train();opt.zero_grad(set_to_none=True)
            z,cat=self.pre.transform(x);pieces=[];auxiliaries=[];diagnostics=[]
            for start in range(0,len(x),128):
                p,a,d=self.net(z[start:start+128],cat[start:start+128],c['mechanism'].endswith('_pc'))
                pieces.append(p);auxiliaries.append(a*len(p));diagnostics.append(d)
            phi=torch.cat(pieces);aux=sum(auxiliaries)/len(x)
            w,fitp,loo,lev=adapt(phi,ty,c['ridge'])
            risk=loo if c['mechanism'].startswith('deleted') else fitp
            mae=(risk-ty).abs().mean();loss=mae+c['auxiliary_weight']*aux
            if not torch.isfinite(loss):raise ValueError('FIT objective')
            if c['mechanism']!='fixed_features':
                loss.backward()
                def grad(prefix):
                    ps=[p.grad.flatten() for n,p in self.net.named_parameters()
                        if n.startswith(prefix) and p.grad is not None]
                    return float(torch.cat(ps).norm()) if ps else 0.
                gn=grad('blocks');ng=grad('numeric')
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):
                    raise ValueError('Nonfinite gradient')
                nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step()
            else:gn=ng=0.
            # Private audit retains exact functional movement; no row targets are serialized here.
            events.append(dict(step=step,FIT_only=True,rows=len(x),support_rows=len(x),
                FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),
                conditional_head_deleted=c['mechanism'].startswith('deleted'),
                differentiation_through_support_solve=True,attention_gradient_norm=gn,numeric_gradient_norm=ng,
                leverage_max=float(lev.detach().max()),leverage_mean=float(lev.detach().mean()),
                function_RMS=float(risk.detach().square().mean().sqrt()),
                energy_before=float(np.mean([d['energy_before'] for d in diagnostics])),
                energy_after=float(np.mean([d['energy_after'] for d in diagnostics])),
                representation_sha256=hashlib.sha256(phi.detach().numpy().tobytes()).hexdigest()))
            if step in checkpoints or step==budget:inspect(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen;self.coefficients=bestcoef
        return dict(steps=chosen,parameters=sum(p.numel() for p in self.net.parameters()),
                    curves=curves,stage_events=events)

def create(config):return Model(config)
