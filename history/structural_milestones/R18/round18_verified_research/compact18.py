"""Fold-fitted finite response models. The mixture is fit to training likelihood,
not outer OOF labels. It is a new implementation, not recovered R17 code.
"""
import numpy as np
from itertools import product
from scipy.special import erf,logsumexp

class CompactCurve18:
 def __init__(self,target='time',center_mix=.5,group='pressure3',grid=.005,temperature=2.,offset=0.,width='local'):
  self.target=target;self.center_mix=center_mix;self.group=group;self.grid=grid;self.temperature=temperature;self.offset=offset;self.width=width
 def _basis(self,X,w):
  z=(X[self.cols].to_numpy()-self.loc)/self.scl
  A=[(X.spout_no.to_numpy()==2).astype(float)]
  for j,k in enumerate(self.ref.kinds):
   v=w[j]*z[:,j]
   A.append(erf(v) if k=='erf' else np.tanh(v) if k=='tanh' else np.arctan(v) if k=='atan' else np.maximum(v,0) if k=='relu' else np.sin(v))
  if self.target=='time':A.append(np.tanh(w[-1]*z[:,-2]*z[:,-1]+self.pair_shift))
  return np.column_stack(A)@self.M
 def fit(self,X,y,pred,ref,context):
  self.ref=ref;n=len(ref.kinds);self.cols=list(ref.features)+(['coal_rate','all_quality'] if self.target=='time' else [])
  xx=context[self.cols].to_numpy();pub=np.median(xx,0);self.scl=xx.std(0)
  original=ref.mean[:n]+ref.std[:n]*ref.p[:2*n:2]
  if self.target=='time':original=np.r_[original,ref.mean[-2:]+ref.std[-2:]*ref.p[2*n+1:2*n+3]]
  self.loc=(1-self.center_mix)*pub+self.center_mix*original
  self.pair_shift=self.center_mix*ref.p[-1] if self.target=='time' else 0.
  eff=np.exp(ref.p[1:2*n:2])*self.scl[:n]/ref.std[:n]
  if self.target=='time':eff=np.r_[eff,np.exp(ref.p[2*n])*np.prod(self.scl[-2:]/ref.std[-2:])]
  if self.width=='native':widths=[eff]
  elif self.target=='time':
   if self.width=='local':widths=[np.array([a,a,1,a,b]) for a in [1.1,1.2,1.3] for b in [1.6,1.8,2.0]]
   elif self.width=='wide':widths=[np.array([a,a,1,a,b]) for a in [1.0,1.1,1.2,1.3,1.4] for b in [1.5,1.65,1.8,1.95,2.1]]
   elif self.width=='fixed':widths=[np.array([1.2,1.2,1.,1.2,1.8])]
   elif self.width=='individual':widths=[eff*np.array([a,a,1,a,b]) for a in [.95,1.,1.05] for b in [.9,1.,1.1]]
   else:raise ValueError(self.width)
  else:
   rounded=np.round(eff/.05)*.05
   if self.width=='fixed':widths=[rounded]
   elif self.width=='local':widths=[rounded*np.array([a,a,a,a,b]) for a in [.95,1.,1.05] for b in [.95,1.,1.05]]
   elif self.width=='wide':widths=[rounded*np.array([a,a,a,a,b]) for a in [.9,.95,1.,1.05,1.1] for b in [.9,1.,1.1]]
   elif self.width=='individual':widths=[eff*np.array([a,a,a,a,b]) for a in [.95,1.,1.05] for b in [.95,1.,1.05]]
   else:raise ValueError(self.width)
  q=1+n+int(self.target=='time');self.M=np.eye(q)
  if self.target=='time' and self.group!='free':
   # Raw columns: spout, hot-erf, pressure-tanh, ratio-relu, throat-atan, coal-quality.
   if self.group=='pressure3':
    self.M=np.zeros((6,5));self.M[0,0]=1;self.M[1,1]=1;self.M[2,2]=3;self.M[3,2]=1;self.M[4,3]=1;self.M[5,4]=1
   elif self.group=='both':
    self.M=np.zeros((6,4));self.M[0,0]=1;self.M[1,1]=-1;self.M[4,1]=1;self.M[2,2]=3;self.M[3,2]=1;self.M[5,3]=1
   elif self.group=='hot':
    self.M=np.zeros((6,5));self.M[0,0]=1;self.M[1,1]=-1;self.M[4,1]=1;self.M[2,2]=1;self.M[3,3]=1;self.M[5,4]=1
   else:raise ValueError(self.group)
  elif self.target=='iron' and self.group!='free':
   if self.group=='oxygen_consumption':
    self.M=np.zeros((6,5));self.M[0,0]=1;self.M[1,1]=1;self.M[2,2]=1;self.M[4,2]=-1;self.M[3,3]=1;self.M[5,4]=1
   elif self.group=='pig_fuel2':
    self.M=np.zeros((6,5));self.M[0,0]=1;self.M[1,1]=1;self.M[2,2]=1;self.M[3,3]=2;self.M[5,3]=1;self.M[4,4]=1
   elif self.group=='air_oxygen':
    self.M=np.zeros((6,5));self.M[0,0]=1;self.M[1,1]=3;self.M[2,1]=2;self.M[3,2]=1;self.M[4,3]=1;self.M[5,4]=1
   elif self.group=='pig_cons_fuel':
    self.M=np.zeros((6,4));self.M[0,0]=1;self.M[1,1]=1;self.M[2,2]=1;self.M[3,3]=2;self.M[4,3]=-1.5;self.M[5,3]=1
   elif self.group=='two_groups':
    self.M=np.zeros((6,3));self.M[0,0]=1;self.M[1,1]=3;self.M[2,1]=2;self.M[3,2]=2;self.M[4,2]=-1.5;self.M[5,2]=1
   elif self.group=='two_groups_spout':
    self.M=np.zeros((6,2));self.M[1,0]=3;self.M[2,0]=2;self.M[0,1]=-.5;self.M[3,1]=2;self.M[4,1]=-1.5;self.M[5,1]=1
   else:raise ValueError(self.group)
  t=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-.38*np.log(y[:,1])
  if self.offset:
   pp=np.log(pred[:,1]) if self.target=='time' else np.log(pred[:,0])-.38*np.log(pred[:,1]);t=t-self.offset*(pp-ref.predict(X))
  self.mean_target=t.mean();t=t-self.mean_target
  stored=[];best=1e10
  for w in widths:
   A=self._basis(X,w);mu=A.mean(0);A=A-mu;G=A.T@A;h=A.T@t
   c=np.linalg.solve(G+1e-10*np.eye(len(h)),h);sse=float(t@t-c@h);best=min(best,sse)
   if self.grid:
    center=np.round(c/self.grid)*self.grid
    coef=center+np.array(list(product([-1,0,1],repeat=len(c))))*self.grid
    err=sse+np.einsum('ni,ij,nj->n',coef-c,G,coef-c)
   else:coef=c[None,:];err=np.array([sse])
   stored.append((w,mu,coef,err))
  var=best/max(1,len(t)-len(c));all_energy=np.concatenate([x[3] for x in stored]);lw=-.5*(all_energy-all_energy.min())/(max(var,1e-9)*self.temperature);weights=np.exp(lw-logsumexp(lw))
  self.parts=[];k=0
  for w,mu,cs,err in stored:
   z=weights[k:k+len(cs)];k+=len(cs);coef=z@cs;self.parts.append((w,coef,float(mu@coef)))
  self.diagnostics=dict(states=len(weights),width_structures=len(widths),groups=self.M.shape[1],estimated_noise_variance=var,minimum_sse=best,entropy=float(-weights@np.log(np.maximum(weights,1e-300))),context_rows=len(context))
  return self
 def predict_log(self,X):
  y=np.full(len(X),self.mean_target)
  for w,c,mu in self.parts:y+=self._basis(X,w)@c-mu
  return y
 def predict(self,X):
  d=self.predict_log(X)-self.ref.predict(X)
  return np.c_[.38*d,d] if self.target=='time' else np.c_[d,np.zeros(len(d))]
