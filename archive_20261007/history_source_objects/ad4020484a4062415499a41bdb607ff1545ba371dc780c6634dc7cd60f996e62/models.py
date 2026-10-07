"""From-scratch feature interaction and conditional-density models.

No pretrained weights, memory teachers, sample IDs, or T2 output is a model input.
All preprocessing and analytic starting functions are fitted on FIT only.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import copy,itertools,math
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
def create(cfg):return SparseTensor(cfg) if cfg['family']=='sparse_tensor' else Neural(cfg)
