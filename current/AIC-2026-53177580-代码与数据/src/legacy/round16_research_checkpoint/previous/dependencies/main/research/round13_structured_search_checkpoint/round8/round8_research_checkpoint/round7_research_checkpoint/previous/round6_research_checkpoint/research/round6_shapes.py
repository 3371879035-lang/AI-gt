"""Round-six curve models. Fit uses only arguments supplied by the caller."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf, expit
from sklearn.preprocessing import QuantileTransformer
from pure_model import IRON, TIME
from time_shape import TimeShape

class Shape6:
 def __init__(self,target='iron',kinds=None,clip=None,coordinate='raw',center_reg=3.,linear=0.,quad=0.,loss='linear',f_scale=.04,pair='tanh',weight=0.,joint=True,fuel_mode=None,fuel_bound=2.5):
  self.target=target;self.features=IRON if target=='iron' else TIME
  self.kinds=kinds or (['tanh','tanh','tanh','tanh','sin'] if target=='iron' else ['erf','tanh','relu','atan'])
  self.clip=clip;self.coordinate=coordinate;self.center_reg=center_reg;self.linear=linear;self.quad=quad;self.loss=loss;self.f_scale=f_scale;self.pair=pair;self.weight=weight;self.joint=joint;self.fuel_mode=fuel_mode;self.fuel_bound=fuel_bound
 def coords(self,X,fit=False):
  arr=X[self.features+(['coal_rate','all_quality'] if self.target=='time' else [])].to_numpy()
  if fit:
   self.mean=arr.mean(0);self.std=arr.std(0)
   if self.coordinate in ['rank','gaussian']:
    self.q=QuantileTransformer(n_quantiles=min(500,len(arr)),output_distribution='uniform' if self.coordinate=='rank' else 'normal',random_state=42).fit(arr)
  if self.coordinate in ['rank','gaussian']:
   z=self.q.transform(arr);return (z-.5)*3.464 if self.coordinate=='rank' else z
  z=(arr-self.mean)/self.std
  if self.coordinate.startswith('asinh'):z=np.arcsinh(z/float(self.coordinate[5:]))*float(self.coordinate[5:])
  return z
 def design(self,z,sp,p):
  n=len(self.features);parts=[np.ones(len(z)),sp];pen=[0.,0.]
  for j,k in enumerate(self.kinds):
   c,ls=p[2*j:2*j+2];q=np.exp(ls)*(z[:,j]-c)
   if self.clip is not None:q=np.clip(q,-self.clip,self.clip)
   if j==n-1 and self.target=='iron' and self.fuel_mode:
    a=self.fuel_bound
    if self.fuel_mode=='qclip':q=np.clip(q,-a,a)
    elif self.fuel_mode=='zclip':q=np.exp(ls)*np.clip(z[:,j]-c,-a,a)
    elif self.fuel_mode=='qtanh':q=a*np.tanh(q/a)
    elif self.fuel_mode=='qatan':q=a*np.arctan(q/a)
    elif self.fuel_mode=='zatan':q=np.exp(ls)*a*np.arctan((z[:,j]-c)/a)
    elif self.fuel_mode=='qerf':q=a*erf(q/a)
    elif self.fuel_mode=='damped':pass
   f=TimeShape.function(q,k)
   if j==n-1 and self.target=='iron' and self.fuel_mode=='damped': f*=np.exp(-self.fuel_bound*q*q)
   parts.append(f);pen.append(0.)
  if self.target=='time':
   ls,c1,c2,d=p[2*n:];q=np.exp(ls)*(z[:,n]-c1)*(z[:,n+1]-c2)+d
   parts.append(TimeShape.function(q,self.pair));pen.append(0.)
  if self.linear:
   for j in range(n):parts.append(z[:,j]);pen.append(self.linear)
  if self.quad:
   for j in range(n):parts.append(z[:,j]**2);pen.append(self.quad)
  return np.column_stack(parts),np.array(pen)
 def fit(self,X,y,initial=None,weights=None):
  z=self.coords(X,True);sp=(X.spout_no.values==2).astype(float);y=np.asarray(y);n=len(self.features)
  center=np.median(z,0);p=np.zeros(2*n+4*int(self.target=='time'));p[:2*n:2]=center[:n];p[1:2*n:2]=.15
  pi=np.arange(0,2*n,2);prior=center[:n]
  if self.target=='time':p[2*n:]=[.6,center[n],center[n+1],0];pi=np.r_[pi,2*n+1,2*n+2];prior=np.r_[prior,center[n:]]
  if initial is not None and self.coordinate=='raw':p=initial.p.copy()
  w=np.ones(len(y)) if weights is None else np.asarray(weights)**self.weight
  sw=np.sqrt(w/w.mean())
  def solve(p):
   a,pen=self.design(z,sp,p);return np.linalg.solve(a.T@(a*w[:,None])+np.diag(pen)+1e-9*np.eye(a.shape[1]),a.T@(y*w))
  def fun(p):
   a,pen=self.design(z,sp,p);c=solve(p)
   return np.r_[sw*(a@c-y),np.sqrt(pen)*c,self.center_reg*(p[pi]-prior),.001*p]
  opt=least_squares(fun,p,bounds=(-3,3),max_nfev=100,ftol=1e-8,xtol=1e-8,diff_step=1e-4)
  p=opt.x;c=solve(p)
  if self.loss!='linear' or self.joint:
   # Jointly optimize shape AND coefficients. Robustifying only a variable-
   # projection outer residual would leave the coefficients at an L2 solution.
   def funjoint(pc):
    p=pc[:len(opt.x)];c=pc[len(opt.x):];a,pen=self.design(z,sp,p)
    return np.r_[sw*(a@c-y),np.sqrt(pen)*c,self.center_reg*(p[pi]-prior),.001*p]
   opt2=least_squares(funjoint,np.r_[p,c],bounds=(np.r_[np.full(len(p),-3),np.full(len(c),-np.inf)],np.r_[np.full(len(p),3),np.full(len(c),np.inf)]),loss=self.loss,f_scale=self.f_scale,max_nfev=150,ftol=1e-8,xtol=1e-8,diff_step=1e-4)
   p=opt2.x[:len(p)];c=opt2.x[len(p):]
  self.p=p;self.c=c;self.train_loss=float(np.mean((self.design(z,sp,p)[0]@c-y)**2));return self
 def predict(self,X):return self.design(self.coords(X),(X.spout_no.values==2).astype(float),self.p)[0]@self.c


class QuantizedShape(Shape6):
 def __init__(self,step=.01,strength=30,**kwargs):
  super().__init__(**kwargs);self.step=step;self.strength=strength
 def fit(self,X,y,initial=None,weights=None):
  super().fit(X,y,initial,weights)
  z=self.coords(X);sp=(X.spout_no.values==2).astype(float);n=len(self.features);p0=self.p.copy();c0=self.c.copy();nc=len(p0)
  pi=np.arange(0,2*n,2);prior=np.median(z[:,:n],axis=0)
  if self.target=='time':pi=np.r_[pi,2*n+1,2*n+2];prior=np.r_[prior,np.median(z[:,n:],axis=0)]
  def fun(pc):
   p=pc[:nc];c=pc[nc:];a,pen=self.design(z,sp,p)
   eff=c[1:].copy()
   for j,k in enumerate(self.kinds):
    if k in ['relu','linear']:eff[j+1]*=np.exp(p[2*j+1])
   amp=self.strength*self.step/np.pi*np.sin(np.pi*eff/self.step)
   return np.r_[a@c-y,np.sqrt(pen)*c,self.center_reg*(p[pi]-prior),.001*p,amp]
  opt=least_squares(fun,np.r_[p0,c0],bounds=(np.r_[np.full(nc,-3),np.full(len(c0),-np.inf)],np.r_[np.full(nc,3),np.full(len(c0),np.inf)]),max_nfev=150,ftol=1e-8,xtol=1e-8,diff_step=1e-4)
  self.p=opt.x[:nc];self.c=opt.x[nc:];return self


class ScalePriorShape(Shape6):
 def __init__(self,step=.2,strength=1.,metric='iqr',amplitude=0.,**kw):
  super().__init__(**kw);self.step=step;self.strength=strength;self.metric=metric;self.amplitude=amplitude
 def fit(self,X,y,initial=None,weights=None):
  super().fit(X,y,initial,weights)
  z=self.coords(X);sp=(X.spout_no.values==2).astype(float);n=len(self.features);p0=self.p.copy();c0=self.c.copy();nc=len(p0)
  pi=np.arange(0,2*n,2);prior=np.median(z[:,:n],axis=0)
  if self.target=='time':pi=np.r_[pi,2*n+1,2*n+2];prior=np.r_[prior,np.median(z[:,n:],axis=0)]
  scale=np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0) if self.metric=='iqr' else np.ones(z.shape[1])
  si=[j for j,k in enumerate(self.kinds) if k not in ['relu','softplus','linear']]
  def fun(pc):
   p=pc[:nc];c=pc[nc:];a,pen=self.design(z,sp,p)
   effective=np.exp(p[1:2*n:2][si])*scale[si]
   if self.target=='time':effective=np.r_[effective,np.exp(p[2*n])*scale[n]*scale[n+1]]
   residual=[a@c-y,np.sqrt(pen)*c,self.center_reg*(p[pi]-prior),.001*p,self.strength*self.step/np.pi*np.sin(np.pi*effective/self.step)]
   if self.amplitude:
    eff=c[1:].copy()
    for j,k in enumerate(self.kinds):
     if k in ['relu','linear']:eff[j+1]*=np.exp(p[2*j+1])
    residual.append(self.amplitude*.01/np.pi*np.sin(np.pi*eff/.01))
   return np.concatenate(residual)
  opt=least_squares(fun,np.r_[p0,c0],bounds=(np.r_[np.full(nc,-3),np.full(len(c0),-np.inf)],np.r_[np.full(nc,3),np.full(len(c0),np.inf)]),max_nfev=150,ftol=1e-8,xtol=1e-8,diff_step=1e-4)
  self.p=opt.x[:nc];self.c=opt.x[nc:];return self
