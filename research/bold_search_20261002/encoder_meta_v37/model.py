"""FIT episodes meta-learn an encoder initialization, not only an adaptive head."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import copy
import numpy as np
import torch
from torch.func import functional_call
from encoder_base import Net,Preprocessor,adapt,state_hash
from common import metric
torch.set_num_threads(1)

def updated(params,loss,step=.05,create_graph=True,active=None):
    names=[n for n in params if active is None or n in active]
    grad=torch.autograd.grad(loss,[params[n] for n in names],create_graph=create_graph,
        allow_unused=True)
    g={n:(torch.zeros_like(params[n]) if v is None else v) for n,v in zip(names,grad)}
    norm=torch.sqrt(sum(v.square().sum() for v in g.values())+1e-20)
    scale=torch.clamp(2./norm,max=1.)
    fast={n:(p-step*scale*g[n] if n in g else p) for n,p in params.items()}
    return fast,float(norm.detach())

def episode_indices(ids,seed,step):
    canonical=np.argsort(ids,kind='stable')
    rng=np.random.default_rng(seed+3701+step*101)
    ix=canonical[rng.permutation(len(canonical))]
    ns=min(256,max(8,len(ix)//2));nq=min(128,len(ix)-ns)
    return ix[:ns],ix[ns:ns+nq]

def configs():
    return [dict(id=f'G_{o}_{m}',method='encoder_meta',line='encoder_meta',
        origin=o,mechanism=m,max_steps=120,checkpoints=[0,20,40,80,120],
        inner_step=.05,ridge=.01) for o in ('time','dual','direct')
        for m in ('episodic','head_adapt','encoder_adapt','encoder_adapt_pc')]

class Model:
    def __init__(self,config):self.config=dict(config)
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids).copy(),np.asarray(query_ids).copy()
        if len(set(f))!=len(f) or len(set(q))!=len(q) or set(f)&set(q):raise ValueError('Actual FIT/query identities')
        self.fit_ids,self.query_ids=f,q
    def basis(self,params,x):
        z,cat=self.pre.transform(x);ps=[];aux=[]
        for start in range(0,len(x),128):
            p,a,d=functional_call(self.net,params,(z[start:start+128],cat[start:start+128],
                self.config['mechanism'].endswith('_pc')))
            ps.append(p.double());aux.append(a*len(p))
        return torch.cat(ps),sum(aux)/len(x)
    def target(self,x,y,unit):
        o=self.config['origin']
        if o=='time':v=(y[:,1:2]-x[:,23:24])/unit[1]
        elif o=='dual':v=(y-x[:,22:24])/unit
        else:v=y/unit
        return torch.tensor(v,dtype=torch.float64)
    def conditioned(self,params,x,y,create_graph):
        # Adaptation contains support targets only. No meta-query targets passed here.
        unit=np.asarray(y).mean(0);t=self.target(x,y,unit)
        p,a=self.basis(params,x);w,f,deleted,h=adapt(p,t,self.config['ridge'])
        risk=(f-t).abs().mean();mode=self.config['mechanism'];gn=0.
        if mode.startswith('encoder_adapt'):
            fast,gn=updated(params,risk+.01*a,self.config['inner_step'],create_graph)
            p,a=self.basis(fast,x);w,f,deleted,h=adapt(p,t,self.config['ridge'])
        elif mode=='head_adapt':
            fast=params
            grad=torch.autograd.grad(risk,w,create_graph=create_graph)[0]
            w=w-self.config['inner_step']*grad
            gn=float(grad.detach().norm())
        else:fast=params
        return fast,w,unit,dict(support_gradient_norm=gn,support_rows=len(x),
            leverage_max=float(h.detach().max()),support_MAE=float(risk.detach()))
    def decode(self,x,v,unit):
        o=self.config['origin'];v=np.asarray(v,float)
        if o=='direct':return np.maximum(v*unit,1e-6)
        p=np.asarray(x,float)[:,22:24].copy()
        if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Lawful own-FIT OOF')
        if o=='time':p[:,1]=np.maximum(p[:,1]+v[:,0]*unit[1],1e-6)
        else:p=np.maximum(p+v*unit,1e-6)
        return p
    def refresh(self,x,y):
        self.net.train()
        params=dict(self.net.named_parameters())
        fast,w,u,d=self.conditioned(params,x,y,False)
        self.cached_params={n:v.detach().clone() for n,v in fast.items()}
        self.coefficients=w.detach().clone();self.unit=u.copy()
        self.net.eval()
        return d
    def predict(self,x):
        if self.steps==0 and self.config['origin']!='direct':
            return np.asarray(x,float)[:,22:24].copy()
        self.net.eval()
        with torch.no_grad():p,a=self.basis(self.cached_params,x)
        return self.decode(x,(p@self.coefficients).numpy(),self.unit)
    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if not hasattr(self,'fit_ids') or len(self.fit_ids)!=len(x) or len(x)<16:
            raise ValueError('Bound FIT required')
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():
            raise ValueError('Official FIT targets')
        if self.config['origin']!='direct' and not np.isfinite(x[:,22:24]).all():
            raise ValueError('Legal own-FIT parent')
        self.pre=Preprocessor().fit(x);torch.manual_seed(seed);self.net=Net(len(self.pre.categories))
        opt=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.0001)
        c=self.config;budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen completed step')
        points=[p for p in (c['checkpoints'] if fixed is None else [0,budget]) if p<=budget]
        points=sorted(set(points));curves=[];events=[];best=-float('inf');chosen=0;saved=None
        self.steps=0
        def record(step):
            nonlocal best,chosen,saved
            self.steps=step;d=self.refresh(x,y);pred=self.predict(x)
            row=dict(step=step,training=metric(y,pred),
                initialization_sha256=state_hash(self.net.state_dict()),
                conditioned_encoder_sha256=state_hash(self.cached_params),
                preprocessing_sha256=self.pre.digest(),full_FIT_conditioning=d,
                floor_fraction=float(np.mean(pred<=1e-6)))
            if fixed is None and selection is not None:
                row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]))
                score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:
                best=score;chosen=step
                saved=(copy.deepcopy(self.net.state_dict()),copy.deepcopy(self.cached_params),
                    self.coefficients.clone(),self.unit.copy())
        record(0)
        for step in range(1,budget+1):
            s,q=episode_indices(self.fit_ids,seed,step)
            if set(self.fit_ids[s])&set(self.fit_ids[q]):raise ValueError('Episode role overlap')
            self.net.train();opt.zero_grad(set_to_none=True);params=dict(self.net.named_parameters())
            fast,w,u,d=self.conditioned(params,x[s],y[s],True)
            phi,aux=self.basis(fast,x[q]);t=self.target(x[q],y[q],u)
            risk=(phi@w-t).abs().mean();loss=risk+.01*aux
            loss.backward()
            gradients=[p.grad.flatten() for p in self.net.parameters() if p.grad is not None]
            g=torch.cat(gradients)
            if not torch.isfinite(g).all():raise ValueError('Non-finite full meta-gradient')
            norm=float(g.norm());torch.nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step()
            events.append(dict(step=step,metaquery_rows=len(q),
                actual_episode_role_sha256=__import__('hashlib').sha256(
                    self.fit_ids[s].tobytes()+self.fit_ids[q].tobytes()).hexdigest(),
                metaquery_MAE=float(risk.detach()),meta_gradient_norm=norm,
                initialization_sha256=state_hash(self.net.state_dict()),
                conditioned_encoder_sha256=state_hash(fast),**d))
            if step in points:record(step)
        self.net.load_state_dict(saved[0]);self.cached_params=saved[1]
        self.coefficients,self.unit=saved[2:];self.steps=chosen;self.net.eval()
        return dict(steps=chosen,curves=curves,stage_events=events,
            parameters=sum(p.numel() for p in self.net.parameters()))

def create(config):return Model(config)
