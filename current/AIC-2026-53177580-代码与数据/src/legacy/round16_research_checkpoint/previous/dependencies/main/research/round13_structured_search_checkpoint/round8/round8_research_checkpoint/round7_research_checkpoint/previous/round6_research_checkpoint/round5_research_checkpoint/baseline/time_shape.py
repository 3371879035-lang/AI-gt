"""Low dimensional time-shape extensions; fit statistics use training rows only."""
import numpy as np
from scipy.special import erf, expit, stdtr
from scipy.optimize import least_squares
from median_model import MedianPure
from pure_model import TIME

class TimeShape(MedianPure):
 def __init__(self,kinds=('erf','tanh','softplus','atan'),pair_kind='tanh',center_reg=3.,spout_mode=None,spout_reg=100.,shape_reg=0.,extra=None,extra_reg=100.):
  super().__init__(TIME,kinds,True,center_reg=center_reg)
  self.pair_kind=pair_kind;self.spout_mode=spout_mode;self.spout_reg=spout_reg;self.shape_reg=shape_reg;self.extra=extra;self.extra_reg=extra_reg
 @staticmethod
 def function(q,k):
  if k=='tanh':return np.tanh(q)
  if k=='erf':return erf(q)
  if k=='atan':return np.arctan(q)
  if k=='softplus':return np.logaddexp(0,q)
  if k=='relu':return np.maximum(q,0)
  if k=='smoothrelu':return .5*(q+np.sqrt(1+q*q))
  if k=='normalrelu':return .5*q*(1+erf(q/np.sqrt(2)))+np.exp(-q*q/2)/np.sqrt(2*np.pi)
  if k=='huberrelu':return np.where(q>1,q,np.where(q < -1,0,(q+1)**2/4))
  if k.startswith('rational'):
   power=float(k[8:]);return q/(1+np.abs(q)**power)**(1/power)
  if k.startswith('student'):return 2*stdtr(float(k[7:]),q)-1
  if k=='asinh':return np.arcsinh(q)
  if k=='clip':return np.clip(q,-1,1)
  if k=='expsat':return np.sign(q)*(1-np.exp(-abs(q)))
  if k.startswith('relupow'):return np.maximum(q,0)**float(k[7:])
  if k.startswith('softpow'):return np.logaddexp(0,q)**float(k[7:])
  if k=='gompertz':return np.exp(-np.exp(np.clip(-q,-12,12)))
  if k=='sin':return np.sin(q)
  raise ValueError(k)
 def basis(self,z,p,zp):
  v=[]
  for j,k in enumerate(self.kinds):
   c,ls=p[2*j:2*j+2];q=np.exp(ls)*(z[:,j]-c);v.append(self.function(q,k))
  ls,c1,c2,d=p[8:12];q=np.exp(ls)*(zp[:,0]-c1)*(zp[:,1]-c2)+d
  v.append(self.function(q,self.pair_kind))
  return np.column_stack(v)
 def design(self,z,sp,p,zp):
  b=self.basis(z,p,zp);parts=[np.ones(len(z)),sp,b]
  if self.spout_mode=='amplitude':parts.append((sp-.5)[:,None]*b)
  if self.spout_mode=='linear':parts.append((sp-.5)[:,None]*z)
  if self.spout_mode=='quadratic':parts.append((sp-.5)[:,None]*np.column_stack([z,z*z]))
  if self.extra=='squaredmain':parts.append(b*b)
  if self.extra=='pairmargins':parts.append(zp)
  if self.extra=='pairmargins2':parts.append(np.column_stack([zp,zp*zp]))
  if self.extra=='allpairs':parts.append(np.column_stack([b[:,i]*b[:,j] for i in range(5) for j in range(i+1,5)]))
  return np.column_stack(parts)
 def fit(self,X,y):
  a=X[self.features].values;self.mean=a.mean(0);self.std=a.std(0);z=(a-self.mean)/self.std
  a=X[['coal_rate','all_quality']].values;self.pm=a.mean(0);self.ps=a.std(0);zp=(a-self.pm)/self.ps;sp=(X.spout_no.values==2).astype(float);t=np.asarray(y)
  center=np.median(z,axis=0);pi=np.array([0,2,4,6,9,10]);prior=np.r_[center,np.median(zp,axis=0)]
  def solve(p):
   a=self.design(z,sp,p,zp);pen=np.zeros(a.shape[1]);pen[7:]=self.extra_reg if self.extra else self.spout_reg
   return np.linalg.solve(a.T@a+np.diag(pen)+1e-10*np.eye(a.shape[1]),a.T@t),pen
  def fun(p):
   a=self.design(z,sp,p,zp);c,pen=solve(p)
   return np.r_[a@c-t,np.sqrt(pen)*c,.001*p,self.center_reg*(p[pi]-prior)]
  fits=[]
  for start in [0.,.4]:
   p=np.zeros(12);p[:8:2]=center;p[1:8:2]=start;p[8:]=[.6,0,.17,0]
   opt=least_squares(fun,p,max_nfev=100,bounds=(-3,3),ftol=1e-7,xtol=1e-7,diff_step=5e-4)
   fits.append((np.sum(fun(opt.x)**2),opt.x))
  self.train_loss,self.p=min(fits,key=lambda x:x[0]);self.c,self.penalty_=solve(self.p);return self
