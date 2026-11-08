"""Jointly refit shared-response shapes and amplitudes on training labels only."""
import numpy as np
from scipy.optimize import least_squares
from compact18 import CompactCurve18
from scipy.special import logsumexp
from itertools import product
class JointShared18(CompactCurve18):
 def __init__(self,center_reg=3.,width_reg=.3,anchor_grid=0.,**kw):
  super().__init__(**kw);self.center_reg=center_reg;self.width_reg=width_reg;self.anchor_grid=anchor_grid
 def fit(self,X,y,pred,ref,context):
  super().fit(X,y,pred,ref,context)
  startloc=self.loc.copy();old=self.loc.copy();scl=self.scl;n=len(ref.kinds)
  eff=np.exp(ref.p[1:2*n:2])*scl[:n]/ref.std[:n]
  if self.target=='time':eff=np.r_[eff,np.exp(ref.p[2*n])*np.prod(scl[-2:]/ref.std[-2:])]
  med=np.median(context[self.cols].to_numpy(),0)
  wprior=np.log(np.maximum(.1,np.round(eff/.1)*.1));nwidth=len(eff)
  self.shared_time=self.target=='time' and self.width in ['fixed','local']
  if self.shared_time:
   wp=np.log([1.2,1.8]);x0=np.r_[wp,(startloc-med)/scl]
   def getw(p):return np.array([np.exp(p[0]),np.exp(p[0]),1.,np.exp(p[0]),np.exp(p[1])])
   nw=2
  else:
   wp=wprior;x0=np.r_[np.log(eff),(startloc-med)/scl];nw=nwidth
   def getw(p):return np.exp(p[:nw])
  t=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-.38*np.log(y[:,1])
  if self.offset:
   pp=np.log(pred[:,1]) if self.target=='time' else np.log(pred[:,0])-.38*np.log(pred[:,1]);t=t-self.offset*(pp-ref.predict(X))
  def solve(p):
   self.loc=med+scl*p[nw:];A=np.c_[np.ones(len(X)),self._basis(X,getw(p))];coef=np.linalg.lstsq(A,t,rcond=None)[0];return A,coef
  def fun(p):
   A,coef=solve(p);return np.r_[A@coef-t,self.center_reg*p[nw:],self.width_reg*(p[:nw]-wp)]
  opt=least_squares(fun,x0,max_nfev=60,ftol=1e-8,xtol=1e-8,gtol=1e-8,bounds=(np.r_[np.full(nw,-1.5),np.full(len(scl),-.6)],np.r_[np.full(nw,1.5),np.full(len(scl),.6)]))
  self.opt_p=opt.x;A,coef=solve(opt.x);self.w=getw(opt.x);self.coef=coef
  if self.grid:
   # Marginalize the intercept analytically unless an explicit raw-intercept grid is used.
   if self.anchor_grid:
    G=A.T@A;c=coef;grids=np.r_[self.anchor_grid,np.full(len(c)-1,self.grid)];atoms=np.round(c/grids)*grids+np.array(list(product([-1,0,1],repeat=len(c))))*grids
   else:
    mean=A[:,1:].mean(0);a=A[:,1:]-mean;G=a.T@a;c=coef[1:];grids=np.full(len(c),self.grid);atoms=np.round(c/grids)*grids+np.array(list(product([-1,0,1],repeat=len(c))))*grids
   noise=np.sum((t-A@coef)**2)/max(1,len(t)-len(opt.x)-len(coef));lw=-.5*np.einsum('ni,ij,nj->n',atoms-c,G,atoms-c)/(max(noise,1e-9)*self.temperature);prob=np.exp(lw-logsumexp(lw));ec=prob@atoms
   self.coef=ec if self.anchor_grid else np.r_[t.mean()-mean@ec,ec]
  self.diagnostics=dict(success=bool(opt.success),iterations=opt.nfev,cost=float(opt.cost),coef=self.coef.tolist(),widths=self.w.tolist(),centers=((self.loc-med)/scl).tolist())
  return self
 def predict_log(self,X):return np.c_[np.ones(len(X)),self._basis(X,self.w)]@self.coef
