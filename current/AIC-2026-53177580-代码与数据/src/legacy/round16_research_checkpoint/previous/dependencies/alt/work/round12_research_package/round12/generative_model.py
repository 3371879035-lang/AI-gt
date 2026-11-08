"""Shared-shape generative regression with training-only parameter estimation.
Optionally accepts features-only reference population; that path is transductive.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf
from scipy.stats.mstats import hdquantiles
from pure_model import TIME,IRON
from time_shape import TimeShape

class GenerativeShape:
 def __init__(self,target='time',center_strength=3.,scale_strength=0.,amplitude_step=0.,amplitude_strength=0.,scale_metric='std',share='all',center='median',kinds=None,beta=.38,weight=0.,link=0.,pairkind='tanh',shift=False):
  self.target=target;self.features=TIME if target=='time' else IRON;self.kinds=kinds or (['erf','tanh','relu','atan'] if target=='time' else ['tanh']*4+['sin'])
  self.center_strength=center_strength;self.scale_strength=scale_strength;self.amplitude_step=amplitude_step;self.amplitude_strength=amplitude_strength;self.scale_metric=scale_metric;self.share=share;self.center=center;self.beta=beta;self.weight=weight;self.link=link;self.pairkind=pairkind;self.shift=shift
 def coords(self,X):return (X[self.cols].to_numpy()-self.location)/self.scale
 def design(self,z,sp,p):
  n=len(self.features);b=[np.ones(len(z)),sp]
  for j,k in enumerate(self.kinds):b.append(TimeShape.function(np.exp(p[n+j])*(z[:,j]-p[j]),k))
  if self.target=='time':
   q=np.exp(p[2*n])*(z[:,n]-p[2*n+1])*(z[:,n+1]-p[2*n+2])+(p[-1] if self.shift else 0)
   b.append(TimeShape.function(q,self.pairkind))
  return np.column_stack(b)
 def fit(self,X,y,context=None):
  self.cols=self.features+(['coal_rate','all_quality'] if self.target=='time' else [])
  a=X[self.cols].values if context is None else np.r_[X[self.cols].values,context[self.cols].values]
  if self.center=='median':self.location=np.median(a,0)
  elif self.center=='hd':self.location=np.array(hdquantiles(a,prob=[.5],axis=0))[0]
  elif self.center=='trim':self.location=np.mean(np.sort(a,axis=0)[int(.35*len(a)):int(.65*len(a))],0)
  elif self.center=='mean':self.location=np.mean(a,0)
  if self.scale_metric=='std':self.scale=np.std(a,0)
  elif self.scale_metric=='iqr':self.scale=np.quantile(a,.75,axis=0)-np.quantile(a,.25,axis=0)
  else:self.scale=np.median(abs(a-self.location),axis=0)*1.4826
  z=self.coords(X);sp=(X.spout_no.values==2).astype(float);n=len(self.features)
  logt=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-self.beta*np.log(y[:,1])
  self.ycenter=logt.mean();t=logt-self.ycenter if self.link==0 else np.expm1(self.link*(logt-self.ycenter))/self.link
  p=np.r_[np.zeros(n),np.full(n,np.log(1.2)),[np.log(1.8),0,0]+([0] if self.shift else []) if self.target=='time' else []]
  nc=len(p);w=y[:,1 if self.target=='time' else 0]**self.weight;w=w/w.mean();sw=np.sqrt(w)
  c=np.linalg.lstsq(self.design(z,sp,p)*sw[:,None],t*sw,rcond=None)[0]
  si=np.array([n+j for j,k in enumerate(self.kinds) if k not in ['relu','linear','softplus'] and (self.share=='all' or k=='tanh')]);ci=np.r_[np.arange(n),[2*n+1,2*n+2] if self.target=='time' else []].astype(int)
  def residual(par):
   p=par[:nc];c=par[nc:];r=[sw*(self.design(z,sp,p)@c-t),self.center_strength*p[ci],.0001*p]
   if self.scale_strength:
    v=p[si]
    if self.share in ['all','tanh']:r.append(self.scale_strength*(v-v.mean()))
    elif self.share=='lattice':r.append(self.scale_strength*.2/np.pi*np.sin(np.pi*np.exp(v)/.2))
   if self.amplitude_step:
    cc=c[1:].copy()
    for j,k in enumerate(self.kinds):
     if k=='relu':cc[j+1]*=np.exp(p[n+j])
    r.append(self.amplitude_strength*self.amplitude_step/np.pi*np.sin(np.pi*cc/self.amplitude_step))
   return np.concatenate(r)
  opt=least_squares(residual,np.r_[p,c],bounds=(np.r_[np.full(nc,-3),np.full(len(c),-np.inf)],np.r_[np.full(nc,3),np.full(len(c),np.inf)]),max_nfev=100,ftol=1e-7,xtol=1e-7)
  self.p=opt.x[:nc];self.c=opt.x[nc:];self.report={'cost':float(opt.cost),'nfev':int(opt.nfev),'p':self.p.tolist(),'c':self.c.tolist()};return self
 def predict(self,X):
  r=self.design(self.coords(X),(X.spout_no.values==2).astype(float),self.p)@self.c
  return self.ycenter+r if self.link==0 else self.ycenter+np.log1p(np.maximum(-.99,self.link*r))/self.link
