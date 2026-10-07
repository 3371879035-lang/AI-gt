"""From-scratch feature interaction and conditional-density models.

No pretrained weights, memory teachers, sample IDs, or T2 output is a model input.
All preprocessing and analytic starting functions are fitted on FIT only.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import copy,itertools,math
from scipy.linalg import block_diag
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import SplineTransformer
from common import metric
torch.set_num_threads(1)

def elementary(v,order):
    """Elementary symmetric product: every factor comes from a distinct field."""
    s1=v.sum(-1)
    if order==1:return s1/math.sqrt(v.shape[-1])
    s2=(v*v).sum(-1)
    if order==2:e=(s1*s1-s2)/2
    elif order==3:e=(s1**3-3*s1*s2+2*(v**3).sum(-1))/6
    elif order==4:e=(s1**4-6*s1*s1*s2+3*s2*s2+8*s1*(v**3).sum(-1)-6*(v**4).sum(-1))/24
    else:raise ValueError('Supported interaction order is 1..4')
    return e/math.sqrt(math.comb(v.shape[-1],order))

class Representation:
    def fit(self,x,y):
        self.center=x.mean(0);self.scale=np.maximum(x.std(0),1e-6)
        z=self.z(x);self.spline=SplineTransformer(n_knots=5,degree=3,include_bias=False,knots='quantile').fit(z)
        b=self.spline.transform(z);self.bmean=b.mean(0);self.bscale=np.maximum(b.std(0),.05)
        self.target_scale=y.mean(0)
        return self
    def z(self,x):return np.clip((np.asarray(x)-self.center)/self.scale,-8,8)
    def basis(self,x):return (self.spline.transform(self.z(x))-self.bmean)/self.bscale
    def design(self,x):return np.c_[np.ones(len(x)),self.basis(x)]
    def starting_coefficients(self,x,y):
        a=self.design(x);t=y/self.target_scale;pen=np.eye(a.shape[1])*.15;pen[0,0]=1e-6
        coef=np.linalg.solve(a.T@a+pen,a.T@t)
        # IRLS is a FIT-only physical absolute-error starting function.
        for _ in range(5):
            for k in range(2):
                w=1/np.sqrt((a@coef[:,k]-t[:,k])**2+.02**2)
                coef[:,k]=np.linalg.solve(a.T@(w[:,None]*a)+pen,a.T@(w*t[:,k]))
        return coef.astype('float32')

class InteractionNet(nn.Module):
    def __init__(self,cfg,rep,coef):
        super().__init__();self.cfg=cfg;self.fields=22;self.perfield=(coef.shape[0]-1)//22
        self.main=nn.Linear(coef.shape[0]-1,2)
        with torch.no_grad():self.main.weight.copy_(torch.tensor(coef[1:].T));self.main.bias.copy_(torch.tensor(coef[0]))
        self.rank=12
        self.field_weight=nn.Parameter(torch.randn(12,22,self.perfield)*.1)
        self.field_bias=nn.Parameter(torch.zeros(12,22))
        self.output=nn.Linear(12,2,bias=False)
        nn.init.normal_(self.output.weight,std=.004)
        if cfg['family']=='attention_tensor':
            self.embedding=nn.Parameter(torch.randn(22,24)*.1)
            self.token=nn.Linear(self.perfield,24)
            self.attn=nn.MultiheadAttention(24,3,batch_first=True)
            self.norm=nn.LayerNorm(24);self.factor=nn.Linear(24,12)
        if cfg['family']=='rational':
            self.numerator=nn.Linear(coef.shape[0]-1,12);self.denominator=nn.Linear(coef.shape[0]-1,12)
    def forward(self,b,z):
        p=self.main(b)
        if self.cfg['family']=='additive':return p
        fields=b.reshape(len(b),22,self.perfield)
        if self.cfg['family']=='attention_tensor':
            tok=self.token(fields)+self.embedding
            h,_=self.attn(tok,tok,tok,need_weights=False)
            v=torch.tanh(self.factor(self.norm(tok+h))).transpose(1,2)
        elif self.cfg['family']=='rational':
            num=self.numerator(b);den=1+torch.nn.functional.softplus(self.denominator(b))
            return p+self.output(num/den)
        else:v=torch.tanh(torch.einsum('njb,rjb->nrj',fields,self.field_weight)+self.field_bias)
        return p+self.output(elementary(v,self.cfg.get('order',2)))

class DensityNet(nn.Module):
    """Conditional logistic mixture with medians decoded in physical units."""
    def __init__(self,cfg,rep,coef):
        super().__init__();self.cfg=cfg;self.components=cfg.get('components',3)
        self.location=nn.Linear(coef.shape[0]-1,2)
        with torch.no_grad():self.location.weight.copy_(torch.tensor(coef[1:].T));self.location.bias.copy_(torch.tensor(coef[0]))
        self.net=nn.Sequential(nn.Linear(coef.shape[0]-1,80),nn.SiLU(),nn.Linear(80,80),nn.SiLU(),nn.Linear(80,2*self.components*3))
        with torch.no_grad():self.net[-1].weight.mul_(.02);self.net[-1].bias.zero_()
    def distribution(self,b):
        h=self.net(b).reshape(len(b),2,self.components,3)
        prob=h[...,0].softmax(-1)
        loc=self.location(b).unsqueeze(-1)+.15*torch.tanh(h[...,1])
        scale=.006+.045*torch.nn.functional.softplus(h[...,2])
        return prob,loc,scale
    def forward(self,b,z):
        w,l,s=self.distribution(b)
        # Deterministic conditional median; no query labels needed.
        with torch.no_grad():
            lo=(l-18*s).min(-1).values;hi=(l+18*s).max(-1).values
            for _ in range(30):
                m=(lo+hi)/2;c=(w*torch.sigmoid((m.unsqueeze(-1)-l)/s)).sum(-1)
                lo=torch.where(c<.5,m,lo);hi=torch.where(c>=.5,m,hi)
            median=(lo+hi)/2
        return median
    def loss(self,b,z,t):
        w,l,s=self.distribution(b);u=(t.unsqueeze(-1)-l)/s
        logpdf=-u-2*torch.nn.functional.softplus(-u)-torch.log(s)
        nll=-torch.logsumexp(torch.log(w.clamp_min(1e-9))+logpdf,dim=-1).mean()
        # Prevent a likelihood-only branch from ignoring the competition's L1 objective.
        anchor=(self.location(b)-t).abs().mean()
        return .04*nll+anchor

class SparseTensor:
    """FIT-only sparse ANOVA spline tensors, selected without inner/outer labels."""
    def __init__(self,cfg):self.cfg=cfg
    def feature_matrix(self,z,fit=False,y=None):
        u=np.tanh(z)
        # Distinct-field terms, including genuine third-order tensor terms.
        if fit:
            pairs=np.array(list(itertools.combinations(range(z.shape[1]),2)),int)
            phi=np.stack([u[:,a]*u[:,b] for a,b in pairs],1)
            score=np.linalg.norm(phi.T@(y-y.mean(0)),axis=1)/(np.linalg.norm(phi,axis=0)+1e-9)
            self.pairs=pairs[np.argsort(score)[-48:]]
            triplets=np.array(list(itertools.combinations(range(z.shape[1]),3)),int)
            phi3=np.stack([u[:,a]*u[:,b]*u[:,c] for a,b,c in triplets],1)
            score=np.linalg.norm(phi3.T@(y-y.mean(0)),axis=1)/(np.linalg.norm(phi3,axis=0)+1e-9)
            self.triples=triplets[np.argsort(score)[-48:]]
        out=[u[:,a]*u[:,b] for a,b in self.pairs]
        if self.cfg.get('order',3)>=3:out.extend(u[:,a]*u[:,b]*u[:,c] for a,b,c in self.triples)
        return np.stack(out,1)
    def fit(self,x,y,selection=None,fixed=None,seed=0):
        self.rep=Representation().fit(x,y);b=self.rep.design(x);t=y/self.rep.target_scale
        inter=self.feature_matrix(self.rep.z(x),True,t);a=np.c_[b,inter]
        pen=np.r_[np.full(b.shape[1],.15),np.full(inter.shape[1],2.)];pen[0]=1e-6
        self.coef=np.linalg.solve(a.T@a+np.diag(pen),a.T@t)
        best=self.coef.copy();curves=[];steps=fixed if fixed is not None else 16;best_loss=float('inf');selected=0
        for step in range(steps+1):
            if step:
                for k in range(2):
                    w=1/np.sqrt((a@self.coef[:,k]-t[:,k])**2+.006**2)
                    self.coef[:,k]=np.linalg.solve(a.T@(w[:,None]*a)+np.diag(pen),a.T@(w*t[:,k]))
            train=metric(y,self.predict(x));row=dict(step=step,training=train)
            if selection is not None:
                val=metric(selection[1],self.predict(selection[0]));row['selection']=val
                if 100-val['score']<best_loss:best_loss=100-val['score'];best=self.coef.copy();selected=step
            curves.append(row)
        if selection is not None:self.coef=best
        return dict(steps=selected if selection is not None else steps,curves=curves)
    def predict(self,x):
        a=np.c_[self.rep.design(x),self.feature_matrix(self.rep.z(x))]
        return np.maximum((a@self.coef)*self.rep.target_scale,1e-6)

class Neural:
    def __init__(self,cfg):self.cfg=cfg
    def fit(self,x,y,selection=None,fixed=None,seed=0):
        torch.manual_seed(seed);np.random.seed(seed);self.rep=Representation().fit(x,y)
        coef=self.rep.starting_coefficients(x,y)
        cls=DensityNet if self.cfg['family']=='density' else InteractionNet
        self.net=cls(self.cfg,self.rep,coef);opt=torch.optim.AdamW(self.net.parameters(),lr=.0015,weight_decay=.001)
        b=torch.tensor(self.rep.basis(x),dtype=torch.float32);z=torch.tensor(self.rep.z(x),dtype=torch.float32);t=torch.tensor(y/self.rep.target_scale,dtype=torch.float32)
        maxsteps=int(fixed if fixed is not None else self.cfg.get('max_steps',500));best=copy.deepcopy(self.net.state_dict());best_loss=float('inf');beststep=0;curves=[]
        for step in range(maxsteps+1):
            if step:
                self.net.train();ix=torch.randperm(len(x))
                for idx in ix.split(256):
                    opt.zero_grad();pred=self.net(b[idx],z[idx])
                    if self.cfg['family']=='density':loss=self.net.loss(b[idx],z[idx],t[idx])
                    else:loss=torch.nn.functional.smooth_l1_loss(pred,t[idx],beta=.008)
                    if not torch.isfinite(loss):raise FloatingPointError('Training loss nonfinite')
                    loss.backward();torch.nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step()
            if step%20==0 or step==maxsteps:
                train=metric(y,self.predict(x));row=dict(step=step,training=train)
                if selection is not None:
                    val=metric(selection[1],self.predict(selection[0]));row['selection']=val
                    if 100-val['score']<best_loss:best_loss=100-val['score'];best=copy.deepcopy(self.net.state_dict());beststep=step
                curves.append(row)
        if selection is not None:self.net.load_state_dict(best)
        return dict(steps=beststep if selection is not None else maxsteps,curves=curves,parameters=sum(p.numel() for p in self.net.parameters()))
    def predict(self,x):
        self.net.eval();out=[]
        with torch.no_grad():
            for a in range(0,len(x),512):
                v=x[a:a+512];out.append(self.net(torch.tensor(self.rep.basis(v),dtype=torch.float32),torch.tensor(self.rep.z(v),dtype=torch.float32)).numpy())
        return np.maximum(np.concatenate(out)*self.rep.target_scale,1e-6)
IRON_FIELDS=[0,3,16,11,18,19,15,4,17,10,5,12,21]
TIME_FIELDS=[11,15,4,5,17,12,21,10,9,20]

class Surface:
    """Positive hierarchical function with FIT-selected smooth tensor surfaces."""
    def __init__(self,task,order=2,physical=True):self.task=task;self.order=order;self.physical=physical
    def blocks(self,x,fit=False):
        idx=IRON_FIELDS if self.task==0 else TIME_FIELDS;v=x[:,idx]
        if fit:
            self.center=v.mean(0);self.scale=np.maximum(v.std(0),1e-6);self.transforms=[]
        z=np.clip((v-self.center)/self.scale,-8,8);out=[]
        for j in range(z.shape[1]):
            if fit:
                tr=None if len(np.unique(z[:,j]))<4 else SplineTransformer(n_knots=3,degree=3,include_bias=False,knots='quantile').fit(z[:,j:j+1])
                self.transforms.append(tr)
            tr=self.transforms[j];out.append(z[:,j:j+1] if tr is None else tr.transform(z[:,j:j+1]))
        return out
    @staticmethod
    def tensor(blocks,indices):
        a=blocks[indices[0]]
        for j in indices[1:]:a=(a[:,:,None]*blocks[j][:,None,:]).reshape(len(a),-1)
        return a
    def design(self,x,fit=False,y=None):
        blocks=self.blocks(x,fit);main=np.c_[np.ones(len(x)),*blocks]
        if fit:
            self.mean_y=float(np.mean(y));t=np.log(y/self.mean_y)
            pen=np.eye(main.shape[1])*.08;pen[0,0]=1e-6
            base=np.linalg.solve(main.T@main+pen,main.T@t);res=t-main@base
            scored=[]
            for c in itertools.combinations(range(len(blocks)),2):
                a=self.tensor(blocks,c);score=np.linalg.norm(a.T@res/np.maximum(np.linalg.norm(a,axis=0),.1))
                scored.append((float(score),c))
            scored.sort(reverse=True);self.terms=[c for _,c in scored[:8]]
            if self.order>=3:
                trip=[]
                for c in itertools.combinations(range(len(blocks)),3):
                    a=self.tensor(blocks,c);score=np.linalg.norm(a.T@res/np.maximum(np.linalg.norm(a,axis=0),.1))
                    trip.append((float(score),c))
                trip.sort(reverse=True);self.terms.extend(c for _,c in trip[:2])
            extras=np.concatenate([self.tensor(blocks,c) for c in self.terms],1)
            self.projection=np.linalg.solve(main.T@main+1e-5*np.eye(main.shape[1]),main.T@extras)
            self.main_dims=main.shape[1]
        extras=np.concatenate([self.tensor(blocks,c) for c in self.terms],1)-main@self.projection
        return np.c_[main,extras]
    def initialize(self,x,y):
        a=self.design(x,True,y);t=np.log(y/self.mean_y)
        self.penalty=np.r_[np.full(self.main_dims,.08),np.full(a.shape[1]-self.main_dims,1.5)];self.penalty[0]=1e-7
        self.coef=np.linalg.solve(a.T@a+np.diag(self.penalty),a.T@t)
        return a,y/self.mean_y
    def update(self,a,t):
        if not self.physical:return
        p=np.exp(np.clip(a@self.coef,-3,3));w=1/np.sqrt((p-t)**2+.009**2)
        precision=a.T@((w*p*p)[:,None]*a)+np.diag(self.penalty)
        direction=np.linalg.solve(precision,a.T@(w*p*(t-p))-self.penalty*self.coef)
        def loss(c):
            e=np.exp(np.clip(a@c,-3,3))-t
            return float(np.sqrt(e*e+.009**2).sum()+.5*(self.penalty*c*c).sum())
        old=loss(self.coef)
        for rate in (1,.5,.25,.125):
            proposed=self.coef+rate*direction
            if loss(proposed)<old:self.coef=proposed;break
    def predict(self,x):return self.mean_y*np.exp(np.clip(self.design(x)@self.coef,-3,3))
    def contributions(self,x):
        a=self.design(x);return a*self.coef

class Functional:
    def __init__(self,cfg):self.cfg=cfg
    def fit(self,x,y,selection=None,fixed=None,seed=0):
        self.time=Surface(1,self.cfg.get('order',2),self.cfg.get('physical',True));at,yt=self.time.initialize(x,y[:,1])
        self.c=.35 if self.cfg.get('coupling','none')!='none' else 0.
        if self.cfg.get('coupling')=='crossfit':
            from sklearn.model_selection import KFold
            oof=np.empty(len(x))
            for a,b in KFold(3,shuffle=True,random_state=seed+91).split(x):
                s=Surface(1,self.cfg.get('order',2),self.cfg.get('physical',True));d,t=s.initialize(x[a],y[a,1])
                for _ in range(12):s.update(d,t)
                oof[b]=s.predict(x[b])
            self.oof_recipe='3-fold FIT-excluding Time, fixed 12 teacher iterations';iron_y=y[:,0]/oof**self.c
        else:iron_y=y[:,0]/y[:,1]**self.c
        self.iron=Surface(0,self.cfg.get('order',2),self.cfg.get('physical',True));ai,yi=self.iron.initialize(x,iron_y)
        curves=[];best=None;bestloss=float('inf');selected=0;n=int(fixed if fixed is not None else 14)
        for step in range(n+1):
            if step:self.time.update(at,yt);self.iron.update(ai,yi)
            row=dict(step=step,training=metric(y,self.predict(x)))
            if selection is not None:
                val=metric(selection[1],self.predict(selection[0]));row['selection']=val
                if 100-val['score']<bestloss:bestloss=100-val['score'];best=copy.deepcopy((self.time.coef,self.iron.coef));selected=step
            curves.append(row)
        if best is not None:self.time.coef,self.iron.coef=best
        return dict(steps=selected if selection is not None else n,curves=curves)
    def predict(self,x):
        t=self.time.predict(x);i=self.iron.predict(x)*t**self.c
        return np.c_[i,t]

class FunctionalGateNet(nn.Module):
    def __init__(self,width,attention):
        super().__init__();self.attention=attention;self.token=nn.Linear(2,24);self.emb=nn.Parameter(torch.randn(width,24)*.03)
        self.attn=nn.MultiheadAttention(24,3,batch_first=True);self.norm=nn.LayerNorm(24)
        self.readout=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,2))
        with torch.no_grad():self.readout[-1].weight.zero_();self.readout[-1].bias.zero_()
    def forward(self,parts):
        h=self.token(parts)+self.emb
        if self.attention:
            a,_=self.attn(h,h,h,need_weights=False);h=self.norm(h+a)
        gate=.6*torch.tanh(self.readout(h))
        return (parts*(1+gate)).sum(1)

class FunctionalAttention:
    """Attention coordinates independently fitted smooth function contributions."""
    def __init__(self,cfg):self.cfg=cfg
    def parts(self,x):
        a=self.base.iron.contributions(x);b=self.base.time.contributions(x);width=max(a.shape[1],b.shape[1]);n=len(x)
        out=np.zeros((n,width,2),np.float32);out[:,:a.shape[1],0]=a;out[:,:b.shape[1],1]=b
        # Keep only 16 summed function groups, rather than hundreds of noisy tokens.
        groups=np.array_split(np.arange(width),16);return np.stack([out[:,g].sum(1) for g in groups],1)
    def fit(self,x,y,selection=None,fixed=None,seed=0):
        torch.manual_seed(seed);self.base=Functional(dict(order=2,physical=True));self.base.fit(x,y,fixed=12,seed=seed)
        self.mean=np.array([self.base.iron.mean_y,self.base.time.mean_y]);self.net=FunctionalGateNet(16,self.cfg.get('attention',True));opt=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.02)
        parts=torch.tensor(self.parts(x));target=torch.tensor(y/self.mean,dtype=torch.float32);best=copy.deepcopy(self.net.state_dict());bestloss=float('inf');chosen=0;curves=[]
        steps=int(fixed if fixed is not None else 300)
        for step in range(steps+1):
            if step:
                for ix in torch.randperm(len(x)).split(256):
                    opt.zero_grad();p=torch.exp(self.net(parts[ix]).clamp(-3,3));loss=torch.nn.functional.smooth_l1_loss(p,target[ix],beta=.009);loss.backward();torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.);opt.step()
            if step%20==0 or step==steps:
                row=dict(step=step,training=metric(y,self.predict(x)))
                if selection is not None:
                    val=metric(selection[1],self.predict(selection[0]));row['selection']=val
                    if 100-val['score']<bestloss:bestloss=100-val['score'];best=copy.deepcopy(self.net.state_dict());chosen=step
                curves.append(row)
        if selection is not None:self.net.load_state_dict(best)
        return dict(steps=chosen if selection is not None else steps,curves=curves,parameters=sum(p.numel() for p in self.net.parameters()))
    def predict(self,x):
        self.net.eval()
        with torch.no_grad():return torch.exp(self.net(torch.tensor(self.parts(x))).clamp(-3,3)).numpy()*self.mean

class SmoothProgramSurface(Surface):
    """FIT-grown symbolic coordinates with roughness-penalized smooth functions.

    Main functions and interactions have different resolutions. Operators are
    composed from current input features only; no outcome or ID is an operand.
    """
    def __init__(self,task,cfg):
        super().__init__(task,2,True);self.cfg=cfg
    @staticmethod
    def operation(v,a,b,kind):
        if kind=='ratio':return v[:,a]/np.maximum(np.abs(v[:,b]),1e-6)
        if kind=='product':return v[:,a]*v[:,b]
        if kind=='difference':return v[:,a]-v[:,b]
        if kind=='log_ratio':return np.log(np.maximum(np.abs(v[:,a]),1e-6)/np.maximum(np.abs(v[:,b]),1e-6))
        raise ValueError('Unknown primitive')
    @staticmethod
    def roughness(n):
        if n<3:return np.eye(n)*.1
        d=np.diff(np.eye(n),n=2,axis=0);return d.T@d
    def fit_column(self,v,knots):
        if len(np.unique(v))<4:return None,v[:,None]
        sp=SplineTransformer(n_knots=knots,degree=3,include_bias=False,knots='quantile').fit(v[:,None]);return sp,sp.transform(v[:,None])
    def design(self,x,fit=False,y=None):
        indices=IRON_FIELDS if self.task==0 else TIME_FIELDS;v=x[:,indices]
        if fit:
            self.center=v.mean(0);self.scale=np.maximum(v.std(0),1e-6);self.transforms=[]
        z=np.clip((v-self.center)/self.scale,-8,8);blocks=[]
        for j in range(v.shape[1]):
            if fit:
                tr,b=self.fit_column(z[:,j],13);self.transforms.append(tr)
            else:
                tr=self.transforms[j];b=z[:,j:j+1] if tr is None else tr.transform(z[:,j:j+1])
            blocks.append(b)
        main=np.c_[np.ones(len(x)),*blocks]
        if fit:
            self.mean_y=float(y.mean());target=np.log(y/self.mean_y)
            penalty=block_diag(np.array([[1e-7]]),*[8*self.roughness(b.shape[1])+.003*np.eye(b.shape[1]) for b in blocks])
            base=np.linalg.solve(main.T@main+penalty,main.T@target);res=target-main@base
            self.program=[];self.operator_transforms=[];scorelist=[]
            kind=self.cfg.get('operator','none')
            if kind!='none':
                for a,b in itertools.combinations(range(v.shape[1]),2):
                    op=self.operation(v,a,b,kind);center=float(np.mean(op));scale=float(max(np.std(op),1e-9));w=np.clip((op-center)/scale,-8,8)
                    sp,basis=self.fit_column(w,5)
                    score=float(np.linalg.norm(basis.T@res/np.maximum(np.linalg.norm(basis,axis=0),.1)))
                    scorelist.append((score,a,b,center,scale,sp))
                scorelist.sort(key=lambda q:q[0],reverse=True)
                for score,a,b,c,s,tr in scorelist[:6]:
                    self.program.append(dict(a=a,b=b,kind=kind,center=c,scale=s,fit_screen_score=score,global_fields=[indices[a],indices[b]]));self.operator_transforms.append(tr)
            self.main_penalty=penalty
        extras=[]
        for p,tr in zip(self.program,self.operator_transforms):
            op=self.operation(v,p['a'],p['b'],p['kind']);w=np.clip((op-p['center'])/p['scale'],-8,8)
            extras.append(w[:,None] if tr is None else tr.transform(w[:,None]))
        if fit:
            self.matrix_penalty=block_diag(self.main_penalty,*[8*self.roughness(b.shape[1])+.05*np.eye(b.shape[1]) for b in extras])
        return np.c_[main,*extras]
    def initialize(self,x,y):
        a=self.design(x,True,y);t=np.log(y/self.mean_y)
        self.coef=np.linalg.solve(a.T@a+self.matrix_penalty,a.T@t);return a,y/self.mean_y
    def update(self,a,t):
        p=np.exp(np.clip(a@self.coef,-3,3));w=1/np.sqrt((p-t)**2+.009**2)
        direction=np.linalg.solve(a.T@((w*p*p)[:,None]*a)+self.matrix_penalty,a.T@(w*p*(t-p))-self.matrix_penalty@self.coef)
        def loss(c):
            e=np.exp(np.clip(a@c,-3,3))-t
            return float(np.sqrt(e*e+.009**2).sum()+.5*c@self.matrix_penalty@c)
        baseline=loss(self.coef)
        for rate in (1,.5,.25,.125):
            if loss(self.coef+rate*direction)<baseline:self.coef+=rate*direction;break

class SmoothProgram:
    def __init__(self,cfg):self.cfg=cfg
    def fit(self,x,y,selection=None,fixed=None,seed=0):
        self.surfaces=[SmoothProgramSurface(k,self.cfg) for k in range(2)];data=[s.initialize(x,y[:,k]) for k,s in enumerate(self.surfaces)]
        best=None;bestloss=float('inf');selected=0;curves=[];steps=int(fixed if fixed is not None else 18)
        for step in range(steps+1):
            if step:
                for s,(a,t) in zip(self.surfaces,data):s.update(a,t)
            row=dict(step=step,training=metric(y,self.predict(x)))
            if selection is not None:
                m=metric(selection[1],self.predict(selection[0]));row['selection']=m
                if 100-m['score']<bestloss:bestloss=100-m['score'];best=copy.deepcopy([s.coef for s in self.surfaces]);selected=step
            curves.append(row)
        if best is not None:
            for s,c in zip(self.surfaces,best):s.coef=c
        return dict(steps=selected if selection is not None else steps,curves=curves)
    def predict(self,x):return np.stack([s.predict(x) for s in self.surfaces],1)

class SmoothAttention(FunctionalAttention):
    def fit(self,x,y,selection=None,fixed=None,seed=0):
        torch.manual_seed(seed);self.base=SmoothProgram(dict(operator=self.cfg.get('operator','product')));self.base.fit(x,y,fixed=12,seed=seed)
        self.base.iron,self.base.time=self.base.surfaces
        self.mean=np.array([self.base.iron.mean_y,self.base.time.mean_y]);self.net=FunctionalGateNet(16,self.cfg.get('attention',True));opt=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.02)
        parts=torch.tensor(self.parts(x));target=torch.tensor(y/self.mean,dtype=torch.float32);best=copy.deepcopy(self.net.state_dict());bestloss=float('inf');chosen=0;curves=[]
        steps=int(fixed if fixed is not None else 300)
        for step in range(steps+1):
            if step:
                for ix in torch.randperm(len(x)).split(256):
                    opt.zero_grad();p=torch.exp(self.net(parts[ix]).clamp(-3,3));loss=torch.nn.functional.smooth_l1_loss(p,target[ix],beta=.009);loss.backward();torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.);opt.step()
            if step%20==0 or step==steps:
                row=dict(step=step,training=metric(y,self.predict(x)))
                if selection is not None:
                    val=metric(selection[1],self.predict(selection[0]));row['selection']=val
                    if 100-val['score']<bestloss:bestloss=100-val['score'];best=copy.deepcopy(self.net.state_dict());chosen=step
                curves.append(row)
        if selection is not None:self.net.load_state_dict(best)
        return dict(steps=chosen if selection is not None else steps,curves=curves,parameters=sum(p.numel() for p in self.net.parameters()))

def create(cfg):
    if cfg['family']=='smooth_program':return SmoothProgram(cfg)
    if cfg['family']=='smooth_attention':return SmoothAttention(cfg)
    if cfg['family']=='functional':return Functional(cfg)
    if cfg['family']=='functional_attention':return FunctionalAttention(cfg)
    return SparseTensor(cfg) if cfg['family']=='sparse_tensor' else Neural(cfg)
