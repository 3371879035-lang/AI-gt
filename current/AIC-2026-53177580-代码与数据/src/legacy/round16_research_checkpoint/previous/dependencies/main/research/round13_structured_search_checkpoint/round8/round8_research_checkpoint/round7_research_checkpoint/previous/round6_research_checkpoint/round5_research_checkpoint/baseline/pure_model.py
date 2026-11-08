import numpy as np
from scipy.special import erf, expit
from scipy.optimize import least_squares

TIME=['hot_air_temp','total_press_diff','air_press_ratio','furnace_throat_temp']
IRON=['air_volume','oxygen','pig','consumption','fuel_rate']
class Pure:
 def __init__(self,features,kinds,pair=False,reg=.0,linear=False,quad=False,loss='linear',fscale=.04,shift_reg=.001):
  self.features=features;self.kinds=kinds;self.pair=pair;self.reg=reg;self.linear=linear;self.quad=quad;self.loss=loss;self.fscale=fscale;self.shift_reg=shift_reg
 def basis(self,z,p,zp):
  parts=[]
  for j,k in enumerate(self.kinds):
   c,ls=p[2*j:2*j+2];q=np.exp(ls)*(z[:,j]-c)
   if k=='tanh':b=np.tanh(q)
   elif k=='softplus':b=np.logaddexp(0,q)
   elif k=='relu':b=np.maximum(q,0)
   elif k=='sin':b=np.sin(q)
   elif k=='atan':b=np.arctan(q)
   elif k=='erf':b=erf(q)
   elif k=='exp':b=np.exp(np.clip(q,-12,12))
   elif k=='gauss':b=np.exp(-q*q/2)
   elif k=='gompertz':b=np.exp(-np.exp(np.clip(-q,-12,12)))
   elif k=='signedpower':b=np.sign(q)*np.abs(q)**.5
   elif k=='linear':b=z[:,j]
   parts.append(b)
  if self.pair:
   ls,c1,c2,d=p[2*len(self.kinds):];parts.append(np.tanh(np.exp(ls)*(zp[:,0]-c1)*(zp[:,1]-c2)+d))
  if self.linear:parts.extend(z.T)
  if self.quad:parts.extend((z*z).T)
  return np.column_stack(parts)
 def design(self,z,sp,p,zp):return np.column_stack([np.ones(len(z)),sp,self.basis(z,p,zp)])
 def fit(self,X,y):
  a=X[self.features].values;self.mean=a.mean(0);self.std=a.std(0);z=(a-self.mean)/self.std
  a=X[['coal_rate','all_quality']].values;self.pm=a.mean(0);self.ps=a.std(0);zp=(a-self.pm)/self.ps;sp=(X.spout_no.values==2).astype(float);n=len(self.kinds);t=np.asarray(y)
  def solve(p):
   a=self.design(z,sp,p,zp);g=np.eye(a.shape[1])*self.reg;g[0,0]=0;g[1,1]=0;return np.linalg.solve(a.T@a+g,a.T@t)
  def fun(p):
   a=self.design(z,sp,p,zp);c=solve(p);return np.r_[a@c-t,np.sqrt(self.reg)*c[2:],self.shift_reg*p]
  fits=[]
  for start in [0.,.4]:
   p=np.zeros(2*n+4*int(self.pair));p[1:2*n:2]=start
   if self.pair:p[2*n:]=[.6,0,.17,0]
   for j,k in enumerate(self.kinds):
    if k=='gauss':p[2*j]=.5
    if k=='relu':p[2*j+1]=0
   opt=least_squares(fun,p,max_nfev=100,bounds=(-3,3),ftol=1e-7,xtol=1e-7,diff_step=5e-4,loss=self.loss,f_scale=self.fscale);fits.append((np.sum(fun(opt.x)**2),opt.x))
  self.train_loss,self.p=min(fits,key=lambda a:a[0]);self.c=solve(self.p);return self
 def predict(self,X):
  z=(X[self.features].values-self.mean)/self.std;zp=(X[['coal_rate','all_quality']].values-self.pm)/self.ps;sp=(X.spout_no.values==2).astype(float);return self.design(z,sp,self.p,zp)@self.c
class PureCoupled:
 def __init__(self,time_kinds=('tanh','tanh','softplus','tanh'),iron_kinds=('tanh','tanh','tanh','tanh','sin'),beta=.38,reg=.0,linear=False,quad=False,power=0,shift_reg=.001):
  self.time_kinds=time_kinds;self.iron_kinds=iron_kinds;self.beta=beta;self.reg=reg;self.linear=linear;self.quad=quad;self.power=power;self.shift_reg=shift_reg
 def tf(self,y):return np.log(y) if self.power==0 else (np.asarray(y)**self.power-1)/self.power
 def itf(self,y):return np.exp(y) if self.power==0 else np.maximum(1+self.power*y,1e-10)**(1/self.power)
 def fit(self,X,y):
  y=np.asarray(y);t=self.tf(y[:,1]);self.tm=Pure(TIME,self.time_kinds,True,self.reg,self.linear,self.quad,shift_reg=self.shift_reg).fit(X,t)
  self.im=Pure(IRON,self.iron_kinds,False,self.reg,self.linear,self.quad,shift_reg=self.shift_reg).fit(X,self.tf(y[:,0]/y[:,1]**self.beta));return self
 def predict(self,X):
  t=self.itf(self.tm.predict(X));iron=self.itf(self.im.predict(X))*t**self.beta;return np.column_stack([iron,t])
