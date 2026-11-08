"""Local parameter marginalization with a training-only Gaussian likelihood.
Antithetic Sobol draws share the Jacobian/Fisher factorization. This is a local
Laplace approximation, not an exact posterior or a noise-floor certificate.
"""
import numpy as np
from copy import deepcopy
from scipy.stats import qmc,norm
from tangent16 import TangentRefit

class ParameterMarginal:
 def __init__(self,target='iron',temperature=1.,kind='posterior',draws=128,mode='all'):
  self.target=target;self.temperature=temperature;self.kind=kind;self.draws=draws;self.mode=mode
 def matrix(self,X):
  m=self.ref;z=m.coords(X);sp=(X.spout_no.to_numpy()==2).astype(float)
  vals=[m.design(z,sp,t[:self.np])[0]@t[self.np:] for t in self.theta_draws]
  return np.array(vals).T
 def fit(self,X,y,ref):
  self.ref=deepcopy(ref);m=self.ref;self.np=len(m.p);theta=np.r_[m.p,m.c];n=len(theta);z=m.coords(X);sp=(X.spout_no.to_numpy()==2).astype(float);f=m.predict(X)
  J=[]
  for j in range(len(theta)):
   t=theta.copy();h=1e-4;t[j]+=h;J.append((m.design(z,sp,t[:self.np])[0]@t[self.np:]-f)/h)
  J=np.column_stack(J);data=J.T@J;prior=np.eye(n)*1e-6;nf=len(m.features)
  for j in range(nf):prior[2*j,2*j]+=(3 if self.target=='time' else 30)**2
  if self.target=='time':
   for j in [2*nf+1,2*nf+2]:prior[j,j]+=9
   for j,k in enumerate(m.kinds):
    if k=='relu':prior[2*j+1,2*j+1]+=1e6
    else:prior[2*j+1,2*j+1]+=(3*np.exp(m.p[2*j+1])*np.cos(np.pi*np.exp(m.p[2*j+1])/.2))**2
   j=2*nf;prior[j,j]+=(3*np.exp(m.p[j])*np.cos(np.pi*np.exp(m.p[j])/.2))**2
  if self.mode=='linear':prior[:self.np,:self.np]+=1e8*np.eye(self.np)
  t=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-.38*np.log(y[:,1]);s2=float(np.mean((t-f)**2));G=data+prior;inv=np.linalg.inv(G)
  cov=inv if self.kind=='posterior' else inv@data@inv
  val,vec=np.linalg.eigh(cov);root=vec*np.sqrt(np.maximum(val,0)*s2*self.temperature)
  u=qmc.Sobol(n,scramble=True,seed=160031).random_base2(int(np.ceil(np.log2(self.draws/2))));eps=norm.ppf(np.clip(u,1e-7,1-1e-7));eps=np.r_[eps,-eps]
  self.theta_draws=theta[None,:]+eps@root.T
  self.theta_draws[:,:self.np]=np.clip(self.theta_draws[:,:self.np],-3,3)
  self.diagnostics=dict(noise_variance=s2,parameter_count=n,effective_df=float(np.trace(data@inv)),max_param_sd=float(np.sqrt(np.diag(cov)*s2).max()))
  return self
 def predict(self,X):
  d=self.matrix(X).mean(1)-self.ref.predict(X)
  return np.c_[.38*d,d] if self.target=='time' else np.c_[d,np.zeros(len(X))]
