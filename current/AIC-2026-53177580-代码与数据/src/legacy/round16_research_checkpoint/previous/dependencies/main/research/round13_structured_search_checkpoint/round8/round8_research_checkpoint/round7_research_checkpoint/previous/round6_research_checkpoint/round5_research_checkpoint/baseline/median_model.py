import numpy as np
from scipy.optimize import least_squares
from pure_model import Pure, PureCoupled, TIME, IRON
class MedianPure(Pure):
 def __init__(self,*args,center_reg=1.,scale_reg=0.,scale_factor=1.4,amplitude_reg=0.,amplitude_step=.01,**kwargs):
  super().__init__(*args,**kwargs);self.center_reg=center_reg;self.scale_reg=scale_reg;self.scale_factor=scale_factor;self.amplitude_reg=amplitude_reg;self.amplitude_step=amplitude_step
 def fit(self,X,y):
  a=X[self.features].values;self.mean=a.mean(0);self.std=a.std(0);z=(a-self.mean)/self.std
  a=X[['coal_rate','all_quality']].values;self.pm=a.mean(0);self.ps=a.std(0);zp=(a-self.pm)/self.ps;sp=(X.spout_no.values==2).astype(float);n=len(self.kinds);t=np.asarray(y)
  center=np.median(z,axis=0);pi=np.arange(0,2*n,2);prior=center.copy()
  if self.pair:
   pi=np.r_[pi,2*n+1,2*n+2];prior=np.r_[prior,np.median(zp,axis=0)]
  lsprior=np.log(self.scale_factor/(np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0)))
  scaleidx=[j for j,k in enumerate(self.kinds) if k not in ['softplus','relu']]
  def solve(p):
   a=self.design(z,sp,p,zp);g=np.eye(a.shape[1])*self.reg;g[0,0]=0;g[1,1]=0;return np.linalg.solve(a.T@a+g,a.T@t)
  def fun(p):
   a=self.design(z,sp,p,zp);c=solve(p);r=[a@c-t,np.sqrt(self.reg)*c[2:],self.shift_reg*p,self.center_reg*(p[pi]-prior),self.scale_reg*(p[1:2*n:2][scaleidx]-lsprior[scaleidx])]
   if self.amplitude_reg:r.append(self.amplitude_reg*np.sin(np.pi*c[2:]/self.amplitude_step)*self.amplitude_step/np.pi)
   return np.concatenate(r)
  fits=[]
  for start in [0.,.4]:
   p=np.zeros(2*n+4*int(self.pair));p[:2*n:2]=center;p[1:2*n:2]=start
   if self.pair:p[2*n:]=[.6,0,.17,0]
   for j,k in enumerate(self.kinds):
    if k=='gauss':p[2*j]=.5
    if k=='relu':p[2*j+1]=0
   opt=least_squares(fun,p,max_nfev=100,bounds=(-3,3),ftol=1e-7,xtol=1e-7,diff_step=5e-4,loss=self.loss,f_scale=self.fscale);fits.append((np.sum(fun(opt.x)**2),opt.x))
  self.train_loss,self.p=min(fits,key=lambda a:a[0]);self.c=solve(self.p);return self
class MedianCoupled(PureCoupled):
 def __init__(self,center_reg=1.,scale_reg=0.,scale_factor=1.4,amplitude_reg=0.,amplitude_step=.01,**kwargs):
  super().__init__(**kwargs);self.center_reg=center_reg;self.scale_reg=scale_reg;self.scale_factor=scale_factor;self.amplitude_reg=amplitude_reg;self.amplitude_step=amplitude_step
 def fit(self,X,y):
  y=np.asarray(y);opts=dict(center_reg=self.center_reg,scale_reg=self.scale_reg,scale_factor=self.scale_factor,amplitude_reg=self.amplitude_reg,amplitude_step=self.amplitude_step)
  self.tm=MedianPure(TIME,self.time_kinds,True,self.reg,self.linear,self.quad,shift_reg=self.shift_reg,**opts).fit(X,self.tf(y[:,1]))
  self.im=MedianPure(IRON,self.iron_kinds,False,self.reg,self.linear,self.quad,shift_reg=self.shift_reg,**opts).fit(X,self.tf(y[:,0]/y[:,1]**self.beta));return self
class SplitMedianCoupled(MedianCoupled):
 def __init__(self,time_center_reg=1.,iron_center_reg=5.,time_scale_reg=0.,iron_scale_reg=0.,**kwargs):
  super().__init__(**kwargs);self.time_center_reg=time_center_reg;self.iron_center_reg=iron_center_reg;self.time_scale_reg=time_scale_reg;self.iron_scale_reg=iron_scale_reg
 def fit(self,X,y):
  y=np.asarray(y);opts=dict(scale_factor=self.scale_factor,amplitude_reg=self.amplitude_reg,amplitude_step=self.amplitude_step)
  self.tm=MedianPure(TIME,self.time_kinds,True,self.reg,self.linear,self.quad,shift_reg=self.shift_reg,center_reg=self.time_center_reg,scale_reg=self.time_scale_reg,**opts).fit(X,self.tf(y[:,1]))
  self.im=MedianPure(IRON,self.iron_kinds,False,self.reg,self.linear,self.quad,shift_reg=self.shift_reg,center_reg=self.iron_center_reg,scale_reg=self.iron_scale_reg,**opts).fit(X,self.tf(y[:,0]/y[:,1]**self.beta));return self
