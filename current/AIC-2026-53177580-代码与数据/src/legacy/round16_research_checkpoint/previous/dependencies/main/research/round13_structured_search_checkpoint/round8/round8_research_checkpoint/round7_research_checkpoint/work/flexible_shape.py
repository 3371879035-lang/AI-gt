import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf
from pure_model import IRON,TIME
from time_shape import TimeShape
class FlexibleShape:
 def __init__(self,target='time',deform='none',strength=.1,link=0,pair_extra=False,center_reg=None,loss='linear',f_scale=.04,weight=0):
  self.target=target;self.deform=deform;self.strength=strength;self.link=link;self.pair_extra=pair_extra;self.center_reg=(3 if target=='time' else 30) if center_reg is None else center_reg;self.loss=loss;self.f_scale=f_scale;self.weight=weight
 def design_prediction(self,z,sp,pars):
  n=len(self.kinds);np_=2*n+4*(self.target=='time');nc=2+n+(self.target=='time');p=pars[:np_];c=pars[np_:np_+nc];a=pars[np_+nc:];off=0;b=[np.ones(len(z)),sp]
  if self.deform in ['warp','pow','mix','skew','odd','even']:
   shape=a[:n];off=n
  for j,kind in enumerate(self.kinds):
   q=(z[:,j]-p[2*j])*np.exp(p[2*j+1]);orig=q.copy()
   if self.deform=='warp':q+=shape[j]*q**3/(1+q*q)
   elif self.deform=='skew':q+=shape[j]*q*q/(1+q*q)
   elif self.deform=='pow':q=np.sign(q)*np.maximum(abs(q),1e-9)**np.exp(shape[j])
   f=TimeShape.function(q,kind)
   if self.deform=='mix':f+=shape[j]*orig/(1+orig*orig)
   elif self.deform=='odd':f+=shape[j]*orig**3*np.exp(-.5*orig*orig)
   elif self.deform=='even':f+=shape[j]*orig**2*np.exp(-.5*orig*orig)
   b.append(f)
  if self.target=='time':
   ls,c1,c2,d=p[2*n:];u=z[:,n]-c1;v=z[:,n+1]-c2;q=np.exp(ls)*u*v+d
   if self.pair_extra:q+=a[off]*u*u+a[off+1]*v*v;off+=2
   b.append(np.tanh(q))
  value=np.column_stack(b)@c
  if self.link:
   u=value-self.ymean
   for k in range(self.link):value+=a[off+k]*u**(k+2)
  return value
 def fit(self,X,y,initial):
  self.features=IRON if self.target=='iron' else TIME+['coal_rate','all_quality'];arr=X[self.features].values;self.mean=arr.mean(0);self.std=arr.std(0);z=(arr-self.mean)/self.std;sp=(X.spout_no.values==2).astype(float)
  self.kinds=['tanh','tanh','tanh','tanh','sin'] if self.target=='iron' else ['erf','tanh','relu','atan'];n=len(self.kinds);np_=len(initial.p);nc=len(initial.c);self.ymean=float(np.mean(y));self.n_extra=n*(self.deform!='none')+2*int(self.pair_extra)+self.link
  p0=np.r_[initial.p,initial.c,np.zeros(self.n_extra)];pi=np.arange(0,2*n,2);prior=np.median(z[:,:n],0)
  if self.target=='time':pi=np.r_[pi,2*n+1,2*n+2];prior=np.r_[prior,np.median(z[:,n:],0)]
  weights=np.exp(self.weight*(y-self.ymean));sw=np.sqrt(weights/weights.mean())
  def fun(pars):return np.r_[(self.design_prediction(z,sp,pars)-y)*sw,self.center_reg*(pars[pi]-prior),.001*pars[:np_],np.sqrt(self.strength)*pars[np_+nc:]]
  opt=least_squares(fun,p0,max_nfev=100,bounds=(np.r_[np.full(np_,-3),np.full(nc,-np.inf),np.full(self.n_extra,-2)],np.r_[np.full(np_,3),np.full(nc,np.inf),np.full(self.n_extra,2)]),ftol=1e-8,xtol=1e-8,diff_step=1e-4,loss=self.loss,f_scale=self.f_scale)
  self.pars=opt.x;self.train_loss=np.mean((self.design_prediction(z,sp,self.pars)-y)**2);return self
 def predict(self,X):return self.design_prediction((X[self.features].values-self.mean)/self.std,(X.spout_no.values==2).astype(float),self.pars)
