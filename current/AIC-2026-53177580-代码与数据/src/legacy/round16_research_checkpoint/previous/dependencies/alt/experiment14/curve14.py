"""Constrained alternative generative links; no held-out labels enter fitting."""
import numpy as np
from scipy.special import erf,expit
from scipy.optimize import least_squares
from scipy.stats import trim_mean

class Curve14:
 def __init__(self,target='time',family='default',center='median',center_reg=10.,scale_reg=0.,power=0.,weight=0.,pair='tanh',amplitude=0.,spoutcenter=False,center_cov='independent',cov_floor=.1,center_scale='correlation'):
  self.target=target;self.family=family;self.center=center;self.center_reg=center_reg;self.scale_reg=scale_reg;self.power=power;self.weight=weight;self.pair=pair;self.amplitude=amplitude;self.spoutcenter=spoutcenter;self.center_cov=center_cov;self.cov_floor=cov_floor;self.center_scale=center_scale
 def fun(self,q,k):
  if k=='tanh':return np.tanh(q)
  if k=='erf':return erf(q)
  if k=='atan':return np.arctan(q)
  if k=='alg':return q/np.sqrt(1+q*q)
  if k=='gd':return 2*np.arctan(np.tanh(q/2))
  if k=='mix':return .5*(np.tanh(.5*q)+np.tanh(2*q))
  if k=='sin':return np.sin(q)
  if k=='relu':return np.maximum(q,0)
  if k=='softplus':return np.logaddexp(0,q)
  if k=='logcosh':return np.logaddexp(q,-q)-np.log(2)
  if k=='sqexp':return np.sign(q)*(1-np.exp(-abs(q)))
  if k=='ramp':return np.clip(q,-1,1)
  if k=='sigmoid2':return 2*expit(q+np.tanh(q))-1
  if k=='atanhpoly':return np.tanh(q+0.1*q**3)
  raise ValueError(k)
 def coords(self,X):return (X[self.columns].to_numpy()-self.loc)/self.scl
 def design(self,z,sp,p):
  n=len(self.kinds);qs=np.exp(p[n:2*n])*(z[:,:n]-p[:n]);a=[np.ones(len(z)),sp]
  for j,k in enumerate(self.kinds):
   q=qs[:,j]
   if self.spoutcenter:q=q-p[-n+j]*sp
   a.append(self.fun(q,k))
  if self.target=='time':
   x=z[:,-2]-p[2*n+1];v=z[:,-1]-p[2*n+2];w=np.exp(p[2*n])
   if self.pair=='product':val=np.tanh(np.sqrt(w)*x)*np.tanh(np.sqrt(w)*v)
   elif self.pair=='bounded':val=np.tanh(w*x*v/np.sqrt(1+.1*(x*x+v*v)))
   elif self.pair=='radial':val=np.tanh(w*x*v)*np.exp(-.05*(x*x+v*v))
   else:val=self.fun(w*x*v,self.pair)
   a.append(val)
  return np.column_stack(a)
 def fit(self,X,y,ref,context=None):
  self.columns=list(ref.features)+(['coal_rate','all_quality'] if self.target=='time' else [])
  self.kinds=list(ref.kinds)
  if self.family!='default':
   if ':' in self.family:
    j,f=self.family.split(':');self.kinds[int(j)]=f
   else:
    self.kinds=[self.family if k not in ['relu','sin'] else k for k in self.kinds]
  pool=X if context is None else context;a=pool[self.columns].to_numpy()
  if self.center=='median':self.loc=np.median(a,axis=0)
  elif self.center=='trim':self.loc=trim_mean(a,.35,axis=0)
  elif self.center=='mean':self.loc=a.mean(0)
  elif self.center.startswith('q'):self.loc=np.quantile(a,float(self.center[1:]),axis=0)
  self.scl=a.std(0)
  self.center_chol=np.eye(a.shape[1])
  if self.center_cov!='independent':
   za=(a-self.loc)/self.scl
   v=np.sign(za) if self.center_cov=='median' else za
   corr=np.corrcoef(v,rowvar=False);corr=(1-self.cov_floor)*corr+self.cov_floor*np.eye(len(corr))
   if self.center_scale=='density':
    den=np.exp(-.5*(za/.15)**2).mean(0)/(.15*np.sqrt(2*np.pi));sd=.5/np.maximum(den,.05);corr=corr*sd[:,None]*sd[None,:]
   val,vec=np.linalg.eigh(corr);self.center_chol=(vec/np.sqrt(np.maximum(val,1e-5)))@vec.T
  z=self.coords(X);sp=(X.spout_no.values==2).astype(float);n=len(self.kinds)
  logy=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-.38*np.log(y[:,1]);self.ymean=logy.mean();t=logy-self.ymean
  if self.power:t=np.expm1(self.power*t)/self.power
  p=np.r_[np.zeros(n),np.log(np.exp(ref.p[1:2*n:2])*self.scl[:n]/ref.std[:n])]
  if self.target=='time':p=np.r_[p,np.log(np.exp(ref.p[2*n])*np.prod(self.scl[-2:]/ref.std[-2:])),0,0]
  if self.spoutcenter:p=np.r_[p,np.zeros(n)]
  nc=len(p);pi=np.r_[np.arange(n),[2*n+1,2*n+2] if self.target=='time' else []].astype(int)
  w=np.exp(self.weight*(logy-logy.mean()));sw=np.sqrt(w);si=np.array([n+j for j,k in enumerate(self.kinds) if k not in ['relu','softplus']]);
  c=np.linalg.lstsq(self.design(z,sp,p)*sw[:,None],t*sw,rcond=None)[0]
  def objective(pc):
   p,c=pc[:nc],pc[nc:];r=[sw*(self.design(z,sp,p)@c-t),self.center_reg*(self.center_chol@p[pi]),.001*p]
   if self.scale_reg:r.append(self.scale_reg*.2/np.pi*np.sin(np.pi*np.exp(p[si])/.2))
   if self.amplitude:
    cc=c[1:].copy()
    for j,k in enumerate(self.kinds):
     if k=='relu':cc[j+1]*=np.exp(p[n+j])
    r.append(self.amplitude*.01/np.pi*np.sin(np.pi*cc/.01))
   if self.spoutcenter:r.append(.3*p[-n:])
   return np.concatenate(r)
  fit=least_squares(objective,np.r_[p,c],bounds=(np.r_[np.full(nc,-3),np.full(len(c),-np.inf)],np.r_[np.full(nc,3),np.full(len(c),np.inf)]),max_nfev=100,ftol=1e-7,xtol=1e-7)
  self.p=fit.x[:nc];self.c=fit.x[nc:];self.cost=float(fit.cost);self.nfev=fit.nfev;return self
 def predict(self,X):
  r=self.design(self.coords(X),(X.spout_no.values==2).astype(float),self.p)@self.c
  return self.ymean+r if self.power==0 else self.ymean+np.log1p(np.maximum(-.99,self.power*r))/self.power
