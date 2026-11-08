"""Partially pooled response curves conditional on spout/regime features."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from round6_shapes import Shape6

class ConditionalShape(Shape6):
 def __init__(self,target='time',gate='spout',strength=3.,kind='shape',center_reg=None):
  super().__init__(target=target,center_reg=(3 if target=='time' else 30) if center_reg is None else center_reg)
  self.gate=gate;self.strength=strength;self.kind=kind
 def gating(self,X,fit=False):
  if self.gate=='spout':return (X.spout_no.to_numpy()==2).astype(float)-.5
  arr=X[self.gate].to_numpy()
  if fit:self.gmean=np.median(arr);self.gscale=np.std(arr)
  return .5*np.tanh((arr-self.gmean)/self.gscale)
 def funpred(self,z,sp,g,p,c,d):
  n=len(self.features);parts=[np.ones(len(z)),sp]
  pdelta=np.zeros(len(p)) if self.kind=='amplitude' else d[:len(p)]
  for j,k in enumerate(self.kinds):
   cp=p[2*j]+g*pdelta[2*j];scale=p[2*j+1]+g*pdelta[2*j+1]
   parts.append(self.f(np.exp(scale)*(z[:,j]-cp),k))
  if self.target=='time':
   t=2*n;ls=p[t]+g*pdelta[t];a=p[t+1]+g*pdelta[t+1];b=p[t+2]+g*pdelta[t+2];offset=p[t+3]+g*pdelta[t+3]
   parts.append(self.f(np.exp(ls)*(z[:,n]-a)*(z[:,n+1]-b)+offset,self.pair))
  a=np.column_stack(parts);out=a@c
  if self.kind!='shape':out+=g*(a[:,2:]@d[-(a.shape[1]-2):])
  return out
 @staticmethod
 def f(q,k):
  from time_shape import TimeShape
  return TimeShape.function(q,k)
 def fit(self,X,y,initial):
  z=self.coords(X,True);sp=(X.spout_no.values==2).astype(float);g=self.gating(X,True);n=len(self.features);y=np.asarray(y);p0=initial.p.copy();c0=initial.c.copy();np_=len(p0);nc=len(c0)
  nd=(np_ if self.kind!='amplitude' else 0)+(nc-2 if self.kind!='shape' else 0)
  pi=np.arange(0,2*n,2);prior=np.median(z,0)
  if self.target=='time':pi=np.r_[pi,2*n+1,2*n+2]
  si=np.r_[np.arange(1,2*n,2)[[0,1,3]],2*n] if self.target=='time' else np.arange(1,2*n,2)
  def fun(par):
   p=par[:np_];c=par[np_:np_+nc];d=par[np_+nc:];r=[self.funpred(z,sp,g,p,c,d)-y,self.center_reg*(p[pi]-prior),self.strength*d,.001*p]
   if self.target=='time':r.append(3*.2/np.pi*np.sin(np.pi*np.exp(p[si])/.2))
   return np.concatenate(r)
  start=np.r_[p0,c0,np.zeros(nd)];lo=np.r_[np.full(np_,-3),np.full(nc,-np.inf),np.full(nd,-2)];hi=np.r_[np.full(np_,3),np.full(nc,np.inf),np.full(nd,2)]
  opt=least_squares(fun,start,bounds=(lo,hi),max_nfev=90,diff_step=1e-4,ftol=2e-7,xtol=2e-7)
  self.p=opt.x[:np_];self.c=opt.x[np_:np_+nc];self.d=opt.x[np_+nc:];return self
 def predict(self,X):return self.funpred(self.coords(X),(X.spout_no.values==2).astype(float),self.gating(X),self.p,self.c,self.d)
