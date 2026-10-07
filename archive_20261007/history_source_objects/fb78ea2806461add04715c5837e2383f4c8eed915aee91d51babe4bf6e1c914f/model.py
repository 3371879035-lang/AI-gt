"""FIT-only additive/ANOVA covariance with explicit Nyström approximation.

Kernel construction follows Duvenaud et al. (2011), arXiv:1112.4394.
No external data or weights. This is not the old Cartesian-knot joint model.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import copy
import math
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)


def metric(y,p):
    error=np.abs(np.asarray(y)-np.asarray(p)).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(error[0]),wmape_time=float(error[1]),score=float(100.-50.*error.sum()))


class GaussianControl:
    def __init__(self,cfg):
        # This module is supplied unchanged by the controller's frozen source
        # bundle. Do not replace actual control with the new ANOVA model.
        from legacy_kernel import JointKernel
        self.model=JointKernel(dict(cfg,coupling='learned'))

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        result=self.model.fit(x,y,selection=None if fixed is not None else selection,fixed=fixed,seed=seed)
        result['objective_kind']='actual_historical_low_rank_gaussian_control'
        result['fixed_ignores_selection']=fixed is not None
        return result

    def predict(self,x):
        return self.model.predict(x)


def elementary_kernels(univariate,max_order):
    """All distinct-field interactions, no repeated powers of one field.

    Input (...,d) contains one-dimensional PSD kernels. Return normalized
    elementary symmetric polynomials e_r/C(d,r), each itself PSD.
    """
    d=univariate.shape[-1]
    power1=univariate.sum(-1)
    out=[power1/d]
    if max_order>=2:
        power2=univariate.square().sum(-1)
        out.append((power1.square()-power2)/(2.*math.comb(d,2)))
    if max_order>=3:
        power3=univariate.pow(3).sum(-1)
        out.append((power1.pow(3)-3.*power1*power2+2.*power3)/(6.*math.comb(d,3)))
    return out


def fit_landmarks(z,count,seed):
    """Farthest point sampling only from FIT standardized features."""
    rng=np.random.default_rng(seed)
    count=min(int(count),len(z))
    if count<2:
        raise ValueError('Need at least two inducing FIT samples')
    chosen=[int(rng.integers(len(z)))]
    distance=np.full(len(z),np.inf)
    for _ in range(count-1):
        delta=z-z[chosen[-1]]
        distance=np.minimum(distance,np.einsum('nd,nd->n',delta,delta))
        distance[chosen]=-np.inf
        chosen.append(int(np.argmax(distance)))
    return np.asarray(chosen,dtype=int)


class ANOVAPrior(nn.Module):
    def __init__(self,x,cfg,seed):
        super().__init__()
        self.order=int(cfg.get('anova_order',1))
        if self.order not in (1,2,3):
            raise ValueError('anova_order must be 1, 2, or 3')
        self.ard=bool(cfg.get('task_ard',False))
        self.center=np.asarray(x,dtype=float).mean(0)
        self.scale=np.maximum(np.asarray(x,dtype=float).std(0),1e-6)
        z=(x-self.center)/self.scale
        self.landmark_idx=fit_landmarks(z,cfg.get('inducing',128),seed)
        self.register_buffer('landmarks',torch.tensor(z[self.landmark_idx],dtype=torch.float64))
        width=x.shape[1] if self.ard else 1
        self.log_length=nn.Parameter(torch.full((width,),math.log(1.5),dtype=torch.float64))
        self.log_amp=nn.Parameter(torch.full((self.order,),math.log(.12),dtype=torch.float64))
        self.log_noise=nn.Parameter(torch.tensor(math.log(.045),dtype=torch.float64))
        self.jitter=float(cfg.get('nystrom_jitter',1e-6))
        if self.jitter<=0:
            raise ValueError('positive Nyström jitter required')

    def standard(self,x):
        return torch.tensor((np.asarray(x,dtype=float)-self.center)/self.scale,dtype=torch.float64)

    def covariance(self,a,b):
        ell=self.log_length.exp().clamp(.08,20.)
        delta=(a[:,None,:]-b[None,:,:])/ell.reshape(1,1,-1)
        univariate=torch.exp(-.5*delta.square())
        components=elementary_kernels(univariate,self.order)
        variance=self.log_amp.exp().clamp(.0001,.8).square()
        return sum(v*k for v,k in zip(variance,components))

    def features(self,z):
        kmm=self.covariance(self.landmarks,self.landmarks)
        kmm=.5*(kmm+kmm.T)+self.jitter*torch.eye(len(kmm),dtype=torch.float64)
        chol=torch.linalg.cholesky(kmm)
        knm=self.covariance(z,self.landmarks)
        phi=torch.linalg.solve_triangular(chol,knm.T,upper=False).T
        # Explicit independent constant function, matching a proper PSD prior.
        return torch.cat([phi,torch.full((len(z),1),.4,dtype=torch.float64)],1)

    def posterior(self,z,target):
        phi=self.features(z)
        noise=self.log_noise.exp().clamp(.008,.3)
        precision=torch.eye(phi.shape[1],dtype=torch.float64)+(phi.T@phi)/noise.square()
        chol=torch.linalg.cholesky(precision)
        rhs=phi.T@target/noise.square()
        coef=torch.cholesky_solve(rhs[:,None],chol)[:,0]
        quad=(target@target)/noise.square()-rhs@coef
        logdet=2*len(z)*torch.log(noise)+2*torch.log(torch.diag(chol)).sum()
        objective=.5*(quad+logdet)/len(z)+.001*self.log_length.square().mean()+.0005*self.log_amp.square().mean()
        return objective,coef,target-phi@coef


class ANOVAModel:
    def __init__(self,cfg):
        self.cfg=dict(cfg)

    def _state(self):
        return copy.deepcopy(([n.state_dict() for n in self.nets],[c.detach().clone() for c in self.coefs]))

    def _restore(self,state):
        for net,weights in zip(self.nets,state[0]):
            net.load_state_dict(weights)
        self.coefs=state[1]

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        with threadpool_limits(limits=1):
            return self._fit(x,y,selection,fixed,seed)

    def _fit(self,x,y,selection,fixed,seed):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if x.ndim!=2 or y.shape!=(len(x),2) or not np.isfinite(x).all() or not np.isfinite(y).all() or (y<=0).any():
            raise ValueError('Need finite FIT x and positive two-target y')
        if self.cfg.get('anova_order',1)>x.shape[1]:
            raise ValueError('Interaction order exceeds FIT feature count')
        steps=int(fixed if fixed is not None else self.cfg.get('max_steps',100))
        if not 0<=steps<=150:
            raise ValueError('Bounded ANOVA evidence permits 0..150 steps')
        torch.manual_seed(seed)
        self.mean=y.mean(0)
        self.nets=[ANOVAPrior(x,self.cfg,seed+k*1009) for k in range(2)]
        z=[net.standard(x) for net in self.nets]
        targets=[torch.tensor(np.log(y[:,k]/self.mean[k]),dtype=torch.float64) for k in range(2)]
        params=[p for net in self.nets for p in net.parameters()]
        optimizer=torch.optim.Adam(params,lr=.025)
        self.coefs=[None,None]
        active_selection=None if fixed is not None else selection
        best=None
        best_score=-np.inf
        chosen=steps
        curves=[]
        for step in range(steps+1):
            if step:
                optimizer.zero_grad()
                objective=sum(net.posterior(a,t)[0] for net,a,t in zip(self.nets,z,targets))
                if not torch.isfinite(objective):
                    raise FloatingPointError('Nonfinite ANOVA evidence')
                objective.backward()
                nn.utils.clip_grad_norm_(params,3.)
                optimizer.step()
            if step%10==0 or step==steps:
                with torch.no_grad():
                    evidence=[]
                    for k,(net,a,t) in enumerate(zip(self.nets,z,targets)):
                        objective,coef,residual=net.posterior(a,t)
                        self.coefs[k]=coef.detach().clone()
                        evidence.append(float(objective))
                    row=dict(step=step,training=metric(y,self.predict(x)),fit_marginal_objective=evidence,
                             noise_std=[float(n.log_noise.exp().clamp(.008,.3)) for n in self.nets],
                             order_variance=[n.log_amp.exp().clamp(.0001,.8).square().tolist() for n in self.nets],
                             lengthscales=[n.log_length.exp().clamp(.08,20.).tolist() for n in self.nets],
                             covariance_kind='nystrom_additive_distinct_field_anova')
                if active_selection is not None:
                    sx,sy=active_selection[:2]
                    row['selection']=metric(sy,self.predict(sx))
                    row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                    if row['selection']['score']>best_score:
                        best_score=row['selection']['score']
                        best=self._state()
                        chosen=step
                curves.append(row)
        if best is not None:
            self._restore(best)
        return dict(steps=chosen,curves=curves,parameters=sum(p.numel() for p in params),
                    objective_kind='gaussian_marginal_evidence_of_declared_nystrom_prior',
                    covariance_approximation='nystrom_not_exact_full_anova_gp',
                    inducing_rows=[len(n.landmark_idx) for n in self.nets],
                    inducing_fit_indices=[n.landmark_idx.tolist() for n in self.nets],
                    query_labels_in_optimizer=False,fixed_ignores_selection=fixed is not None)

    def predict(self,x):
        if self.coefs[0] is None:
            raise RuntimeError('Fit before predict')
        with torch.no_grad(),threadpool_limits(limits=1):
            outputs=np.stack([(net.features(net.standard(x))@coef).numpy() for net,coef in zip(self.nets,self.coefs)],1)
        return np.exp(np.clip(outputs,-3.,3.))*self.mean


def create(cfg):
    return GaussianControl(cfg) if cfg.get('method')=='gaussian_control' else ANOVAModel(cfg)


def recommended_configs():
    """Finite mechanisms, not a seed/optimizer hyperparameter sweep."""
    return [
        dict(id='A_gaussian',method='gaussian_control',kernel='imq',order=2,
             coupling='learned',max_steps=100),
        dict(id='A_additive',method='anova',anova_order=1,task_ard=False,
             inducing=128,max_steps=100),
        dict(id='A_all_pairs',method='anova',anova_order=2,task_ard=False,
             inducing=128,max_steps=100),
        dict(id='A_task_ard_triples',method='anova',anova_order=3,task_ard=True,
             inducing=128,max_steps=100),
    ]
