"""Frozen reconstruction implementation; numerical operations retained from the verified candidate."""
from copy import deepcopy
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from whitened_cubic import WhitenedCubicPursuit


class FormulaCubic(WhitenedCubicPursuit):
    def __init__(self,scale_epsilon=0.,whitening_epsilon=0.,whitening_rule='variance',start_epsilon=0.,
                 energy_epsilon=0.,denominator_epsilon=0.,**kwargs):
        super().__init__(**kwargs)
        self.scale_epsilon=scale_epsilon;self.whitening_epsilon=whitening_epsilon;self.whitening_rule=whitening_rule
        self.start_epsilon=start_epsilon;self.energy_epsilon=energy_epsilon;self.denominator_epsilon=denominator_epsilon
    def coordinates(self,x):
        return np.clip((self.raw(x)-self.scaler.mean_)/(self.scaler.scale_+self.scale_epsilon),-3,3)@self.rotation
    def fit(self,x,residual,time,iron,stages=3):
        self.time,self.iron=deepcopy(time),deepcopy(iron);self.scaler=StandardScaler().fit(self.raw(x))
        z0=np.clip((self.raw(x)-self.scaler.mean_)/(self.scaler.scale_+self.scale_epsilon),-3,3)
        vals,vecs=np.linalg.eigh(z0.T@z0/len(z0))
        denominator=np.sqrt(.2+.8*np.maximum(vals,0)+self.whitening_epsilon) if self.whitening_rule=='variance' else np.sqrt(.2+.8*np.maximum(vals,0))+self.whitening_epsilon
        self.rotation=(vecs/denominator)@vecs.T
        z=z0@self.rotation;lower=np.c_[np.ones(len(z)),z]
        inverse=np.linalg.solve(lower.T@lower+self.projection_alpha*np.eye(lower.shape[1]),lower.T)
        target=np.asarray(residual)-np.mean(residual);r=target.copy();rng=np.random.default_rng(170104)
        self.components=[];self.diagnostics=[];columns=[]
        for stage in range(stages):
            energy=r@r+self.energy_epsilon
            def objective(v):
                norm=np.linalg.norm(v);u=v/norm;t=z@u
                raw=t**3;g=raw-lower@(inverse@raw);num,den=r@g,g@g+self.denominator_epsilon
                jac=3*t[:,None]**2*z;jac-=lower@(inverse@jac)
                grad=-2*num/den*(jac.T@r-num/den*(jac.T@g))/energy
                return -num*num/(den*energy),(grad-u*(u@grad))/norm
            starts=rng.normal(size=(3,z.shape[1]));starts/=np.linalg.norm(starts,axis=1)[:,None]+self.start_epsilon
            fits=[minimize(objective,v,jac=True,method='L-BFGS-B',options=dict(maxiter=25,ftol=1e-8,gtol=1e-6)) for v in starts]
            f=min(fits,key=lambda f:f.fun);u=f.x/np.linalg.norm(f.x)
            raw=(z@u)**3;projection=inverse@raw;col=raw-lower@projection;scale=col.std();col/=scale
            self.components.append((u,projection,scale));columns.append(col)
            self.diagnostics.append(dict(stage=stage,training_direction_objective=float(f.fun),iterations=int(f.nit),success=bool(f.success)))
            a=np.column_stack(columns);co=np.linalg.solve(a.T@a+self.direction_alpha*np.eye(stage+1),a.T@target);r=target-a@co
        self.coef=np.linalg.solve(a.T@a+3000*np.eye(stages),a.T@target)
        return self

