"""Finite local amplitude-lattice posterior with Gaussian within-cell dispersion.
All coefficient estimates, noise scale and lattice neighborhoods are fitted on
current training labels. Shapes inherited from training-only reference models.
Input location/scale may use the inherited unlabelled public context.
"""
import numpy as np
from copy import deepcopy
from itertools import product
from scipy.special import logsumexp
from anova17 import Coordinates17

class LatticePosterior17:
 def __init__(self,target='time',shape='native',grid=.01,spread=.25,offset=False,widthgrid=.2,temperature=1.):
  self.target=target;self.shape=shape;self.grid=grid;self.spread=spread;self.offset=offset;self.widthgrid=widthgrid;self.temperature=temperature
 def design(self,X):
  ref=self.ref;sp=(X.spout_no.to_numpy()==2).astype(float)
  if self.shape=='native':return ref.design(ref.coords(X),sp,ref.p)[0]
  z=(X[self.columns].to_numpy()-self.loc)/self.scale
  from scipy.special import erf
  A=[np.ones(len(z)),sp]
  for j,k in enumerate(ref.kinds):
   v=self.widths[j]*z[:,j];A.append(erf(v) if k=='erf' else np.tanh(v) if k=='tanh' else np.arctan(v) if k=='atan' else np.maximum(v,0) if k=='relu' else np.sin(v))
  if self.target=='time':A.append(np.tanh(self.widths[-1]*z[:,-2]*z[:,-1]))
  return np.column_stack(A)
 def setup(self,X,y,pred,reference,context):
  self.ref=deepcopy(reference);self.columns=list(reference.features)+(['coal_rate','all_quality'] if self.target=='time' else [])
  raw=context[self.columns].to_numpy();self.loc=np.median(raw,0);self.scale=raw.std(0);n=len(reference.kinds)
  w=np.exp(reference.p[1:2*n:2])*self.scale[:n]/reference.std[:n]
  if self.target=='time':w=np.r_[w,np.exp(reference.p[2*n])*np.prod(self.scale[-2:]/reference.std[-2:])]
  if self.shape=='lattice':
   w=np.maximum(self.widthgrid,np.round(w/self.widthgrid)*self.widthgrid)
   if self.target=='time':
    w[[0,1,3]]=np.round(np.median(w[[0,1,3]])/self.widthgrid)*self.widthgrid;w[2]=1.;w[-1]=1.5*w[0]
  self.widths=w
  A=self.design(X);a=A[:,1:];self.mean=a.mean(0);ac=a-self.mean
  t=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-.38*np.log(y[:,1])
  if self.offset:
   p=np.log(pred[:,1]) if self.target=='time' else np.log(pred[:,0])-.38*np.log(pred[:,1]);t=t-(p-reference.predict(X))
  self.ymean=t.mean();t=t-self.ymean;G=ac.T@ac;rhs=ac.T@t
  self.mu=np.linalg.solve(G,rhs);res=t-ac@self.mu;self.noise=float(res@res/(len(t)-a.shape[1]));self.V=np.linalg.inv(G)*self.noise*self.temperature
  return self
 def posterior(self):
  q=len(self.mu)
  if self.grid==0:self.coef=self.mu.copy();self.diagnostics={'continuous':True};return self
  tau=self.grid*self.spread
  centers=np.round(self.mu/self.grid)*self.grid
  # radius expands for diffuse marginals; max 5 atoms per amplitude.
  opts=[centers[j]+self.grid*np.arange(-2,3) for j in range(q)]
  atoms=np.array(list(product(*opts)));S=self.V+tau*tau*np.eye(q);diff=atoms-self.mu
  logw=-.5*np.einsum('ni,ij,nj->n',diff,np.linalg.inv(S),diff);weights=np.exp(logw-logsumexp(logw))
  K=self.V@np.linalg.inv(S);expected=weights@atoms;self.coef=self.mu+K@(expected-self.mu)
  self.diagnostics=dict(atoms=len(atoms),noise=self.noise,mu=self.mu.tolist(),coef=self.coef.tolist(),posterior_atom_entropy=float(-np.sum(weights*np.log(np.maximum(weights,1e-300)))),widths=self.widths.tolist());return self
 def fit(self,X,y,pred,reference,context):return self.setup(X,y,pred,reference,context).posterior()
 def predict_log(self,X):return self.ymean+(self.design(X)[:,1:]-self.mean)@self.coef
 def predict(self,X):
  d=self.predict_log(X)-self.ref.predict(X)
  return np.c_[.38*d,d] if self.target=='time' else np.c_[d,np.zeros(len(d))]
