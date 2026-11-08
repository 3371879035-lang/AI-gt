"""Properly nested, low-dimensional posterior combination.
fit sees inner-OOF predictions and outer-training labels only.
"""
import numpy as np
from scipy.special import logsumexp
class NestedCombination18:
 def __init__(self,tau=.5,intercept_sd=.001,signal='mean',use_iron=True):
  self.tau=tau;self.intercept_sd=intercept_sd;self.signal=signal;self.use_iron=use_iron
 def features(self,components,core,iron_delta):
  d=np.log(components/core[None,:,:]).transpose(1,0,2).copy();d[:,:,0]-=.38*d[:,:,1]
  if self.use_iron:d=np.concatenate([d,iron_delta[:,None,:]],axis=1)
  if self.intercept_sd:d=np.concatenate([np.ones((len(core),1,2)),d],axis=1)
  return d
 def fit(self,y,components,core,iron_delta):
  r=np.log(y/core);r[:,0]-=.38*r[:,1]
  if self.signal=='sign':r=np.sign(r)*r.std(0)*np.sqrt(np.pi/2)
  elif self.signal=='huber':r=np.clip(r,-.06,.06)
  A=self.features(components,core,iron_delta);self.coef=[];self.diagnostics=[]
  for j in range(2):
   a=A[:,:,j];rr=r[:,j];var=max(float(rr@rr/len(rr)),1e-8);G=a.T@a;h=a.T@rr
   taus=[0,.1,.25,.5,1.,2.] if self.tau=='evidence' else [float(self.tau)]
   allw=[];evidence=[]
   for tau in taus:
    sd=np.full(a.shape[1],max(tau,1e-8))
    if self.intercept_sd:sd[0]=self.intercept_sd
    b=a*sd;gg=b.T@b;hh=b.T@rr;J=np.eye(len(sd))+gg/var
    V=np.linalg.solve(J,hh/var);w=sd*V
    ll=-.5*np.linalg.slogdet(J)[1]+.5*(hh/var)@V
    if tau==0:ll-=np.log(2.)
    allw.append(w);evidence.append(ll)
   prob=np.exp(np.array(evidence)-logsumexp(evidence));self.coef.append(prob@np.array(allw));self.diagnostics.append(dict(tau=taus,posterior=prob.tolist(),coefficients=self.coef[-1].tolist()))
  self.coef=np.array(self.coef).T;return self
 def predict(self,components,core,iron_delta):
  a=self.features(components,core,iron_delta);r=np.column_stack([a[:,:,j]@self.coef[:,j] for j in range(2)]);r[:,0]+=.38*r[:,1];return core*np.exp(r)
