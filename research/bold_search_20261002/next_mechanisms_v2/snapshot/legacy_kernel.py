"""Marginal-likelihood-trained functional kernel priors, no external weights.

The function is an independent two-target model. FIT-only inducing centers,
feature scales and Gaussian coefficient posteriors never read query outcomes.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import math,copy
import numpy as np,torch
from torch import nn
from common import metric
torch.set_num_threads(1)
IRON_FIELDS=[0,3,16,11,18,19,15,4,17,10,5,12,21]
TIME_FIELDS=[11,15,4,5,17,12,21,10,9,20]

class FunctionalPrior(nn.Module):
    def __init__(self,x,cfg,task):
        super().__init__();self.cfg=cfg;self.task=task;self.idx=IRON_FIELDS if task==0 else TIME_FIELDS
        v=x[:,self.idx];self.center=v.mean(0);self.scale=np.maximum(v.std(0),1e-6);z=(v-self.center)/self.scale
        self.register_buffer('knots',torch.tensor(np.quantile(z,np.linspace(.04,.96,8),axis=0).T,dtype=torch.float64))
        self.log_gamma=nn.Parameter(torch.full((len(self.idx),),math.log(.6),dtype=torch.float64))
        self.log_amp=nn.Parameter(torch.full((len(self.idx),),math.log(.12),dtype=torch.float64))
        self.log_inter_amp=nn.Parameter(torch.tensor(math.log(.08),dtype=torch.float64))
        self.log_noise=nn.Parameter(torch.tensor(math.log(.045),dtype=torch.float64))
        fields=self.idx
        pairs=[(19,17),(0,3),(11,16)] if task==0 else [(5,17),(10,20),(9,20)]
        self.pairs=[(fields.index(a),fields.index(b)) for a,b in pairs if a in fields and b in fields]
        if cfg.get('gated'):
            self.gate=nn.Sequential(nn.Linear(len(fields),16),nn.Tanh(),nn.Linear(16,len(fields))).double()
            with torch.no_grad():self.gate[-1].weight.mul_(.03);self.gate[-1].bias.zero_()
    def standard(self,x):return torch.tensor(np.clip((x[:,self.idx]-self.center)/self.scale,-8,8),dtype=torch.float64)
    def forward(self,z):
        distance=z.unsqueeze(-1)-self.knots.unsqueeze(0);gamma=self.log_gamma.exp().clamp(.02,12).reshape(1,-1,1)
        b=(1+gamma*distance**2).rsqrt() if self.cfg.get('kernel')=='imq' else torch.exp(-gamma*distance**2/2)
        b=b*self.log_amp.exp().clamp(.0001,.8).reshape(1,-1,1)/math.sqrt(8)
        if self.cfg.get('gated'):b=b*(1+.5*torch.tanh(self.gate(z))).unsqueeze(-1)
        columns=[b.flatten(1),torch.ones((len(z),1),dtype=torch.float64)*.4]
        if self.cfg.get('order',1)>=2:
            for a,c in self.pairs:
                columns.append((b[:,a,:,None]*b[:,c,None,:]).flatten(1)*self.log_inter_amp.exp().clamp(.001,1)/(.12**2))
        if self.cfg.get('order',1)>=3:
            # One low-rank triple channel with three distinct current input fields.
            columns.append(b[:,0]*b[:,3]*b[:,6]*self.log_inter_amp.exp().clamp(.001,1)/(.12**3))
        return torch.cat(columns,1)
    def posterior(self,z,t):
        phi=self(z);noise=self.log_noise.exp().clamp(.008,.3);precision=torch.eye(phi.shape[1],dtype=torch.float64)+(phi.T@phi)/(noise**2)
        chol=torch.linalg.cholesky(precision);rhs=phi.T@t/(noise**2);coef=torch.cholesky_solve(rhs[:,None],chol)[:,0]
        residual=t-phi@coef
        # Matrix determinant lemma and Woodbury: exact for this declared low-rank GP.
        quad=(t@t)/(noise**2)-rhs@coef
        logdet=2*len(z)*torch.log(noise)+2*torch.log(torch.diag(chol)).sum()
        nll=.5*(quad+logdet)/len(z)
        prior=.001*(self.log_gamma**2).mean()+.0005*(self.log_amp**2).mean()
        return nll+prior,coef,residual

class KernelModel:
    def __init__(self,cfg):self.cfg=cfg
    def fit(self,x,y,selection=None,fixed=None,seed=0):
        torch.manual_seed(seed);self.mean=y.mean(0);target=np.log(y/self.mean) if self.cfg.get('log_link',True) else y/self.mean-1
        self.nets=[FunctionalPrior(x,self.cfg,k) for k in range(2)];zs=[n.standard(x) for n in self.nets];ts=[torch.tensor(target[:,k],dtype=torch.float64) for k in range(2)]
        params=[p for n in self.nets for p in n.parameters()];opt=torch.optim.Adam(params,lr=.03)
        self.coefs=[None,None];best=None;bestloss=float('inf');chosen=0;curves=[];steps=int(fixed if fixed is not None else 100)
        for step in range(steps+1):
            if step:
                opt.zero_grad();loss=sum(n.posterior(z,t)[0] for n,z,t in zip(self.nets,zs,ts))
                if not torch.isfinite(loss):raise FloatingPointError('Kernel evidence is nonfinite')
                loss.backward();torch.nn.utils.clip_grad_norm_(params,3.);opt.step()
            if step%10==0 or step==steps:
                with torch.no_grad():
                    evidence=[]
                    for k,(n,z,t) in enumerate(zip(self.nets,zs,ts)):
                        l,c,r=n.posterior(z,t);self.coefs[k]=c.detach().clone();evidence.append(float(l))
                row=dict(step=step,training=metric(y,self.predict(x)),fit_marginal_objective=evidence,noise_std=[float(n.log_noise.exp()) for n in self.nets])
                if selection is not None:
                    m=metric(selection[1],self.predict(selection[0]));row['selection']=m
                    if 100-m['score']<bestloss:bestloss=100-m['score'];best=copy.deepcopy(([n.state_dict() for n in self.nets],self.coefs));chosen=step
                curves.append(row)
        if best is not None:
            for n,s in zip(self.nets,best[0]):n.load_state_dict(s)
            self.coefs=best[1]
        return dict(steps=chosen if selection is not None else steps,curves=curves,parameters=sum(p.numel() for p in params))
    def predict(self,x):
        with torch.no_grad():p=np.stack([(n(n.standard(x))@c).numpy() for n,c in zip(self.nets,self.coefs)],1)
        p=np.exp(np.clip(p,-3,3)) if self.cfg.get('log_link',True) else np.maximum(1+p,.01)
        return p*self.mean
class JointKernel(KernelModel):
    """Unit-Jacobian learned two-target latent coordinate, GP marginal evidence.

    The transformation uses training target Time only while fitting the joint
    likelihood. Inference decodes Iron with the predicted latent Time.
    """
    def fit(self,x,y,selection=None,fixed=None,seed=0):
        torch.manual_seed(seed);self.mean=y.mean(0);logs=torch.tensor(np.log(y/self.mean),dtype=torch.float64)
        self.nets=[FunctionalPrior(x,self.cfg,k) for k in range(2)];zs=[n.standard(x) for n in self.nets]
        kind=self.cfg.get('coupling','learned')
        if kind=='conditional':
            self.coupler=nn.Sequential(nn.Linear(22,16),nn.Tanh(),nn.Linear(16,1)).double()
            with torch.no_grad():self.coupler[-1].weight.mul_(.01);self.coupler[-1].bias.zero_()
        else:self.coupler=nn.Parameter(torch.tensor(.35,dtype=torch.float64),requires_grad=kind=='learned')
        self.center=x.mean(0);self.scale=np.maximum(x.std(0),1e-6);cx=torch.tensor(np.clip((x-self.center)/self.scale,-8,8),dtype=torch.float64)
        extra=list(self.coupler.parameters()) if isinstance(self.coupler,nn.Module) else ([self.coupler] if self.coupler.requires_grad else [])
        params=[p for n in self.nets for p in n.parameters()]+extra;opt=torch.optim.Adam(params,lr=.025);self.coefs=[None,None]
        best=None;bestloss=float('inf');chosen=0;curves=[];steps=int(fixed if fixed is not None else 100)
        for step in range(steps+1):
            c=self.coupling(cx);latent=[logs[:,0]-c*logs[:,1],logs[:,1]]
            if step:
                opt.zero_grad();loss=sum(n.posterior(z,t)[0] for n,z,t in zip(self.nets,zs,latent))+.02*((c-.35)**2).mean()
                loss.backward();torch.nn.utils.clip_grad_norm_(params,3.);opt.step()
            if step%10==0 or step==steps:
                with torch.no_grad():
                    c=self.coupling(cx);latent=[logs[:,0]-c*logs[:,1],logs[:,1]];obj=[]
                    for k,(n,z,t) in enumerate(zip(self.nets,zs,latent)):
                        l,a,_=n.posterior(z,t);self.coefs[k]=a.clone();obj.append(float(l))
                row=dict(step=step,training=metric(y,self.predict(x)),fit_marginal_objective=obj,coupling_mean=float(c.mean()),coupling_std=float(c.std()))
                if selection is not None:
                    m=metric(selection[1],self.predict(selection[0]));row['selection']=m
                    if 100-m['score']<bestloss:
                        bestloss=100-m['score'];state=self.coupler.state_dict() if isinstance(self.coupler,nn.Module) else self.coupler.detach().clone();best=copy.deepcopy(([n.state_dict() for n in self.nets],self.coefs,state));chosen=step
                curves.append(row)
        if best is not None:
            for n,s in zip(self.nets,best[0]):n.load_state_dict(s)
            self.coefs=best[1]
            if isinstance(self.coupler,nn.Module):self.coupler.load_state_dict(best[2])
            else:
                with torch.no_grad():self.coupler.copy_(best[2])
        return dict(steps=chosen if selection is not None else steps,curves=curves,parameters=sum(p.numel() for p in params))
    def coupling(self,z):
        return (.35+.3*torch.tanh(self.coupler(z)[:,0])) if isinstance(self.coupler,nn.Module) else self.coupler.clamp(-1,2).expand(len(z))
    def predict(self,x):
        with torch.no_grad():
            latent=torch.stack([n(n.standard(x))@c for n,c in zip(self.nets,self.coefs)],1)
            z=torch.tensor(np.clip((x-self.center)/self.scale,-8,8),dtype=torch.float64)
            latent[:,0]+=self.coupling(z)*latent[:,1]
            return np.exp(np.clip(latent.numpy(),-3,3))*self.mean
def create(cfg):return JointKernel(cfg) if cfg.get('coupling') else KernelModel(cfg)
