"""Train-only nonlinear response-link and noise-geometry alternatives."""
import numpy as np
from scipy.optimize import least_squares
from round6_shapes import Shape6

class WarpedShape(Shape6):
 def __init__(self,target='time',warp='sum2',strength=1.,center_reg=3.,scale_prior=0.,loss='linear',weight=0.,extra=0.,coord='raw'):
  super().__init__(target=target,center_reg=center_reg)
  self.warp=warp;self.strength=strength;self.scale_prior=scale_prior;self.loss_kind=loss;self.weight_power=weight;self.extra=extra;self.coord=coord
 def components(self,z,sp,p,c):
  a,pen=self.design(z,sp,p);s=a@c
  # Center each main contribution on its training mean.
  v=(a[:,2:]-self.am)*c[2:]
  u=(s-self.ycenter)
  if self.warp=='sum2': q=u[:,None]**2
  elif self.warp=='sum3':q=np.c_[u**2,u**3]
  elif self.warp=='sum4':q=np.c_[u**2,u**3,u**4]
  elif self.warp=='gate':q=sp[:,None]*v
  elif self.warp=='all2':q=np.column_stack([v[:,j]*v[:,k] for j in range(v.shape[1]) for k in range(j+1,v.shape[1])])
  elif self.warp=='self2':q=v*v
  elif self.warp=='link2':q=np.c_[np.exp(u)-1-u,np.exp(-u)-1+u]
  elif self.warp=='saturation':q=np.c_[u**3,u**5]
  elif self.warp=='none':q=np.zeros((len(z),0))
  return s,q
 def fit(self,X,y,initial,weights=None):
  z=self.coords(X,True);sp=(X.spout_no.values==2).astype(float);y=np.asarray(y)
  p0=initial.p.copy();c0=initial.c.copy()[:2+len(self.features)+int(self.target=='time')]
  n=len(self.features);np_=len(p0);nc=len(c0)
  a0=self.design(z,sp,p0)[0];self.am=a0[:,2:].mean(0);self.ycenter=float((a0@c0).mean());_,q0=self.components(z,sp,p0,c0)
  self.qstd=np.maximum(np.std(q0,axis=0),.002)
  pi=np.arange(0,2*n,2);prior=np.median(z[:,:n],0)
  if self.target=='time':pi=np.r_[pi,2*n+1,2*n+2];prior=np.r_[prior,np.median(z[:,n:],0)]
  w=np.ones(len(y)) if weights is None else (weights/np.mean(weights))**self.weight_power
  si=np.array([2*j+1 for j,k in enumerate(self.kinds) if k not in ['relu','softplus','linear']])
  def fun(par):
   p=par[:np_];c=par[np_:np_+nc];gamma=par[np_+nc:];s,q=self.components(z,sp,p,c);out=s+q/self.qstd@gamma
   regs=[np.sqrt(w)*(out-y),self.center_reg*(p[pi]-prior),self.strength*gamma,.001*p]
   if self.scale_prior:regs.append(self.scale_prior*.2/np.pi*np.sin(np.pi*np.exp(p[si])/.2))
   return np.concatenate(regs)
  start=np.r_[p0,c0,np.zeros(q0.shape[1])]
  bounds=(np.r_[np.full(np_,-3),np.full(nc,-np.inf),np.full(q0.shape[1],-.2)],np.r_[np.full(np_,3),np.full(nc,np.inf),np.full(q0.shape[1],.2)])
  opt=least_squares(fun,start,bounds=bounds,max_nfev=100,diff_step=1e-4,ftol=2e-7,xtol=2e-7,loss=self.loss_kind,f_scale=.04)
  self.p=opt.x[:np_];self.c=opt.x[np_:np_+nc];self.gamma=opt.x[np_+nc:];self.cost=opt.cost;return self
 def predict(self,X):
  s,q=self.components(self.coords(X),(X.spout_no.values==2).astype(float),self.p,self.c)
  return s+q/self.qstd@self.gamma
