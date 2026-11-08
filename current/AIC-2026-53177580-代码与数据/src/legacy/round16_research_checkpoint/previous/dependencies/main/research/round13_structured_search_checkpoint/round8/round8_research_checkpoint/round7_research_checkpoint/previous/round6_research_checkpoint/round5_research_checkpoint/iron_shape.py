import numpy as np
from scipy.special import erf,expit,stdtr
from scipy.optimize import least_squares
from median_model import MedianPure
from pure_model import IRON
from time_shape import TimeShape
class IronShape(MedianPure):
 def __init__(self,kinds=('tanh','tanh','tanh','tanh','sin'),center_reg=3.,linear=False,extra_reg=10.,skew=False,coupling='fixed'):
  super().__init__(IRON,kinds,False,center_reg=center_reg,linear=linear)
  self.extra_reg=extra_reg;self.skew=skew;self.coupling=coupling
 def basis(self,z,p,zp):
  a=[]
  for j,k in enumerate(self.kinds):
   c,ls=p[2*j:2*j+2];q=np.exp(ls)*(z[:,j]-c)
   if k=='linear':b=q
   elif k=='sinc':b=np.sin(q)/(1+q*q*.03)
   elif k.startswith('tanhpow'):
    power=float(k[7:]);b=np.tanh(np.sign(q)*abs(q)**power)
   else:b=TimeShape.function(q,k)
   a.append(b)
  return np.column_stack(a)
 def design(self,z,sp,p,zp):
  a=self.basis(z,p,zp);cols=[np.ones(len(z)),sp,a]
  if self.linear:cols.append(z)
  if self.skew:cols.append(a*a)
  if self.coupling!='fixed':cols.append(zp)
  return np.column_stack(cols)
 def fit(self,X,y,actual_time=None):
  a=X[self.features].values;self.mean=a.mean(0);self.std=a.std(0);z=(a-self.mean)/self.std;sp=(X.spout_no.values==2).astype(float);t=np.asarray(y);n=5
  if self.coupling=='fixed':zp=np.zeros((len(X),0))
  else:
   tt=np.log(actual_time);self.tmean=tt.mean();self.tstd=tt.std();tt=(tt-self.tmean)/self.tstd
   zp=tt[:,None] if self.coupling=='linear' else np.c_[tt,tt**2,tt**3]
  center=np.median(z,axis=0)
  def solve(p):
   a=self.design(z,sp,p,zp);pen=np.zeros(a.shape[1]);pen[7:]=self.extra_reg
   return np.linalg.solve(a.T@a+np.diag(pen)+1e-10*np.eye(a.shape[1]),a.T@t),pen
  def fun(p):
   a=self.design(z,sp,p,zp);c,pen=solve(p);return np.r_[a@c-t,np.sqrt(pen)*c,.001*p,self.center_reg*(p[::2]-center)]
  p=np.zeros(10);p[::2]=center;p[1::2]=.15
  opt=least_squares(fun,p,max_nfev=80,bounds=(-3,3),ftol=1e-7,xtol=1e-7,diff_step=5e-4)
  self.p=opt.x;self.c,self.penalty=solve(self.p);self.train_loss=np.sum(fun(self.p)**2);return self
 def predict(self,X,time=None):
  z=(X[self.features].values-self.mean)/self.std;sp=(X.spout_no.values==2).astype(float)
  if self.coupling=='fixed':zp=np.zeros((len(X),0))
  else:
   tt=(np.log(time)-self.tmean)/self.tstd;zp=tt[:,None] if self.coupling=='linear' else np.c_[tt,tt**2,tt**3]
  return self.design(z,sp,self.p,zp)@self.c
