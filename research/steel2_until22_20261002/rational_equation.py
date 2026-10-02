"""Static sparse implicit rational regression, not a dynamical SINDy system.

Reweighted convex LAD equation solves are accepted only after a true current-fit
ratio-L1 plus sparsity objective check. The method is nonconvex overall; local
optimality or exact paper reproduction are not claimed. No query target enters.
"""
import copy,warnings
import numpy as np
import torch
from scipy import sparse
from scipy.optimize import linprog,OptimizeWarning
from threadpoolctl import threadpool_limits
from model_common import Preprocessor

DEFAULTS=dict(origin='direct',denominator='learned',max_steps=12,penalty=.01,
              denominator_min=.5,denominator_max=2.,degree=2)

class EquationFeatures:
    def __init__(self,x,names):
        self.prep=Preprocessor(x,names,1)
        raw=self.raw(x);self.center=raw.mean(0);self.scale=np.maximum(raw.std(0),1e-4)
        z=self.base(x);p=self.polynomial(z)
        self.poly_center=p.mean(0);self.poly_scale=np.maximum(p.std(0),1e-4)

    def raw(self,x):
        t=self.prep.transform(x)
        # Last observed category is the reference, unknown category retained;
        # no ordering or numeric distance is attached to nominal spout.
        return np.c_[t[:,np.arange(0,42,2)],t[:,42:][:,:-2],t[:,-1:]]

    def base(self,x):return (self.raw(x)-self.center)/self.scale

    @staticmethod
    def polynomial(z):
        cols=[z]
        # Numeric degree2 terms plus nominal main effects and numeric-category
        # products. No powers/products of nominal indicators as ordered fields.
        cols.extend((z[:,i]*z[:,j])[:,None] for i in range(21) for j in range(i,21))
        cols.extend((z[:,i]*z[:,j])[:,None] for i in range(21) for j in range(21,z.shape[1]))
        return np.concatenate(cols,1)

    def transform(self,x):
        z=self.base(x);p=self.polynomial(z)
        return np.c_[np.ones(len(x)),(p-self.poly_center)/self.poly_scale],z

def physical_objective(phi,b,target,beta,delta,penalty):
    den=np.clip(1+b@delta,.5,2.)
    return float(np.abs(target-phi@beta/den).mean()+penalty*(np.abs(beta[1:]).sum()+np.abs(delta).sum()))

def equation_solve(phi,b,target,previous_delta,learned=True,penalty=.01):
    n,p=phi.shape;d=b.shape[1] if learned else 0
    design=np.c_[-phi,target[:,None]*b] if learned else -phi
    k=p+d;I=sparse.eye(n,format='csr');Z=sparse.csr_matrix((n,k-1))
    residual_upper=sparse.hstack([sparse.csr_matrix(design),-I,Z],format='csr')
    residual_lower=sparse.hstack([-sparse.csr_matrix(design),-I,Z],format='csr')
    slopes=np.c_[np.zeros(k-1),np.eye(k-1)]
    zi=sparse.csr_matrix((k-1,n));A1=sparse.hstack([sparse.csr_matrix(slopes),zi,-sparse.eye(k-1)],format='csr')
    A2=sparse.hstack([-sparse.csr_matrix(slopes),zi,-sparse.eye(k-1)],format='csr')
    parts=[residual_upper,residual_lower,A1,A2];rhs=[-target,target,np.zeros(k-1),np.zeros(k-1)]
    if learned:
        bound=np.c_[np.zeros((n,p)),b]
        tail=sparse.csr_matrix((n,n+k-1))
        parts.extend([sparse.hstack([sparse.csr_matrix(bound),tail]),sparse.hstack([-sparse.csr_matrix(bound),tail])])
        rhs.extend([np.ones(n),np.full(n,.5)])
    A=sparse.vstack(parts,format='csr');rhs=np.concatenate(rhs)
    den=np.clip(1+b@previous_delta,.5,2.)
    cost=np.r_[np.zeros(k),1/(n*den),np.full(k-1,penalty)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        result=linprog(cost,A_ub=A,b_ub=rhs,bounds=[(None,None)]*k+[(0,None)]*(n+k-1),
            method='highs',options={'threads':1})
    if not result.success:raise RuntimeError('Equation LP failed: '+result.message)
    violation=max(0.,float(np.max(A@result.x-rhs)))
    if violation>1e-6:raise RuntimeError('Equation LP constraints violated')
    beta=result.x[:p];delta=result.x[p:k] if learned else np.zeros(b.shape[1])
    return beta,delta,dict(success=True,solver='HiGHS weighted implicit LAD',iterations=int(result.nit),
        max_constraint_violation=violation,surrogate_objective=float(result.fun),fit_rows=n)

class RationalEquationModel:
    def __init__(self,config,features,beta,delta,center,scale):
        self.config=config;self.features=features;self.beta=beta;self.delta=delta;self.center=center;self.scale=scale

    def normalized(self,x):
        phi,b=self.features.transform(x);den=np.clip(1+b@self.delta,.5,2.)
        return phi@self.beta/den

    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Matching Nx2 parent required')
        with threadpool_limits(limits=1):
            out=np.asarray(parent,float).copy();t=self.center+self.scale*self.normalized(x)
            out[:,1]=t+parent[:,1] if self.config['origin']=='residual' else t
            return out

    def save(self,path):
        state={**self.__dict__,'features':{**self.features.__dict__,'prep':self.features.prep.__dict__}}
        torch.save(state,path)
    @classmethod
    def load(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=False);f=EquationFeatures.__new__(EquationFeatures)
        f.__dict__.update(state['features']);prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(f.prep);f.prep=prep
        state['features']=f;return cls(**state)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection OR frozen refit')
    c={**DEFAULTS,**config}
    if c['origin'] not in ('direct','residual') or c['denominator'] not in ('learned','fixed'):
        raise ValueError('Unknown equation mechanism')
    if any(c[k]!=DEFAULTS[k] for k in DEFAULTS if k not in ('origin','denominator')):raise ValueError('Undeclared budget or penalty')
    x,y,parent,query_x,query_parent=[np.asarray(a,float) for a in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(a).all() for a in (y,parent,query_parent)):
        raise ValueError('Invalid fit/parent domain')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
        steps=12 if c['denominator']=='learned' else 1
    else:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Refit recipe changed')
        steps=int(selected_settings['epochs'])
        if not 0<=steps<=(12 if c['denominator']=='learned' else 1):raise ValueError('Invalid selected prefix')
    with threadpool_limits(limits=1):
        features=EquationFeatures(x,names);phi,b=features.transform(x)
        target=y[:,1]-parent[:,1] if c['origin']=='residual' else y[:,1]
        center=float(np.median(target));scale=max(float(np.std(target)),1e-4);target=(target-center)/scale
        beta=np.zeros(phi.shape[1]);delta=np.zeros(b.shape[1]);model=RationalEquationModel(c,features,beta,delta,center,scale)
        curves=[];best=float('inf');state=None;chosen=0
        for epoch in range(steps+1):
            if callback:callback()
            status={};fraction=0.
            old=physical_objective(phi,b,target,beta,delta,.01)
            if epoch:
                nb,nd,status=equation_solve(phi,b,target,delta,c['denominator']=='learned',.01)
                for power in range(25):
                    fraction=2.**(-power);cb=beta+fraction*(nb-beta);cd=delta+fraction*(nd-delta)
                    objective=physical_objective(phi,b,target,cb,cd,.01)
                    if objective<=old+1e-12:beta,delta=cb,cd;break
                else:fraction=0.
                model.beta=beta;model.delta=delta
            objective=physical_objective(phi,b,target,beta,delta,.01)
            denominator=1+b@delta
            row=dict(epoch=epoch,fit_physical_L1_plus_sparsity=objective,
                fit_time_mae=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),
                accepted_fraction=fraction,LP=status,denominator_range=[float(denominator.min()),float(denominator.max())],
                numerator_nonzero=int(np.count_nonzero(np.abs(beta[1:])>1e-8)),
                denominator_nonzero=int(np.count_nonzero(np.abs(delta)>1e-8)),
                numerator_channels=len(beta),denominator_channels=len(delta),fit_rows=len(x),
                query_labels_used_for_equation=False)
            if selection_y is not None:
                mae=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae']=mae
                if mae<best-1e-10:best=mae;state=(beta.copy(),delta.copy());chosen=epoch
            curves.append(row)
        if state is not None:model.beta,model.delta=state
        settings={**c,'epochs':chosen if selection_y is not None else steps,'target_order':['Iron','Time'],
            'Iron_unchanged':True,'query_labels_used_for_equation':False,
            'positive_bounded_static_ratio_not_dynamical_model':True,
            'selection_only_chooses_equation_prefix':True}
        return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                    selected_settings=settings,curves=curves)
