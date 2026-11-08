"""Explicit transductive feature-only calibration of response coordinates.

context contains *features only*. In CV it may include outer-validation
features plus the fixed competition test features, never any labels. This is
reported separately from inductive validation.
"""
import numpy as np
from scipy.optimize import least_squares
from round6_shapes import Shape6
class ContextShape(Shape6):
 def __init__(self,target='time',center_reg=3,scale_reg=3,scale_mode='grid',context_mode='all'):
  super().__init__(target=target,center_reg=center_reg);self.scale_reg=scale_reg;self.scale_mode=scale_mode;self.context_mode=context_mode
 def fit(self,X,y,initial,context):
  cols=self.features+(['coal_rate','all_quality'] if self.target=='time' else []);a=X[cols].values;n=len(self.features)
  pool=a if self.context_mode=='train' else np.concatenate([a,context[cols].values])
  self.mean=pool.mean(0);self.std=pool.std(0);z=(a-self.mean)/self.std;zp=(pool-self.mean)/self.std
  sp=(X.spout_no.values==2).astype(float);p0=initial.p.copy();c0=initial.c.copy()[:2+n+int(self.target=='time')]
  # Preserve the identical physical starting curve under the new coordinates.
  p0[:2*n:2]=(initial.mean[:n]+initial.std[:n]*p0[:2*n:2]-self.mean[:n])/self.std[:n]
  p0[1:2*n:2]+=np.log(self.std[:n]/initial.std[:n]);pi=np.arange(0,2*n,2);prior=np.median(zp[:,:n],0)
  if self.target=='time':
   p0[2*n]+=np.log(np.prod(self.std[n:]/initial.std[n:]));p0[2*n+1:2*n+3]=(initial.mean[n:]+initial.std[n:]*p0[2*n+1:2*n+3]-self.mean[n:])/self.std[n:];pi=np.r_[pi,2*n+1,2*n+2];prior=np.r_[prior,np.median(zp[:,n:],0)]
  si=np.array([2*j+1 for j,k in enumerate(self.kinds) if k not in ['relu','linear','softplus']]+([2*n] if self.target=='time' else []));np_=len(p0)
  targets=np.r_[np.full(len(si)-1,1.2),1.8] if self.target=='time' else np.round(np.exp(p0[si])/.2)*.2
  def fun(par):
   p,c=par[:np_],par[np_:];pred=self.design(z,sp,p)[0]@c;eff=np.exp(p[si]);pr=.2/np.pi*np.sin(np.pi*eff/.2) if self.scale_mode=='grid' else eff-targets
   return np.r_[pred-y,self.center_reg*(p[pi]-prior),self.scale_reg*pr,.001*p]
  opt=least_squares(fun,np.r_[p0,c0],bounds=(np.r_[np.full(np_,-4),np.full(len(c0),-np.inf)],np.r_[np.full(np_,4),np.full(len(c0),np.inf)]),max_nfev=120,diff_step=1e-4,ftol=2e-8,xtol=2e-8)
  self.p,self.c=opt.x[:np_],opt.x[np_:];self.fit_report={'context_rows':len(pool)-len(X),'target':self.target,'cost':float(opt.cost),'centers':self.p[pi].tolist(),'widths':np.exp(self.p[si]).tolist(),'transductive':self.context_mode!='train'};return self
