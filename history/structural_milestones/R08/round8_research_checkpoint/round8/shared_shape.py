"""Sharing curve widths and smoothing empirical center estimates."""
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import beta
from round6_shapes import Shape6

class SharedShape(Shape6):
 def __init__(self,target='time',center_method='median',center_reg=None,tie=10.,center_scale=0.,kind='base',anchor=0.,amplitude=0.):
  super().__init__(target=target,center_reg=(3 if target=='time' else 30) if center_reg is None else center_reg)
  self.center_method=center_method;self.tie=tie;self.center_scale=center_scale;self.kind=kind;self.anchor=anchor;self.amplitude=amplitude
  if target=='time' and kind=='tanh':self.kinds[0]='tanh'
  if target=='time' and kind=='tanhall':self.kinds=['tanh','tanh','relu','tanh']
 def centers(self,z):
  if self.center_method=='median':return np.median(z,0)
  if self.center_method=='harrell':
   n=len(z);v=np.sort(z,axis=0);w=np.diff(beta.cdf(np.arange(n+1)/n,(n+1)/2,(n+1)/2));return w@v
  if self.center_method.startswith('trim'):
   amount=float(self.center_method[4:]);v=np.sort(z,axis=0);n=len(z);return v[int(n*(.5-amount)):int(n*(.5+amount))].mean(0)
  if self.center_method=='midhinge':return (np.quantile(z,.25,axis=0)+np.quantile(z,.75,axis=0))/2
 def fit(self,X,y,initial):
  z=self.coords(X,True);sp=(X.spout_no.values==2).astype(float);y=np.asarray(y);n=len(self.features)
  p0=initial.p.copy();c0=initial.c.copy();npar=len(p0);prior=self.centers(z);pi=np.arange(0,2*n,2)
  if self.target=='time':pi=np.r_[pi,2*n+1,2*n+2]
  else:prior=prior[:n]
  if self.target=='time':
   inds=np.array([1,3,7,8]);ratios=np.array([1,1,1,1.5])
   if self.kind=='tanh':ratios[0]=4/3;p0[1]+=np.log(4/3)
   if self.kind=='tanhall':ratios=np.array([4/3,1,.75,1.5]);p0[1]+=np.log(4/3);p0[7]+=np.log(.75)
   reference=1.2
  else:
   inds=np.arange(1,2*n,2);ratios=np.maximum(.2,np.round(np.exp(p0[inds])/.2)*.2);reference=1.
  def fun(par):
   p=par[:npar];c=par[npar:];a,pen=self.design(z,sp,p);norm=p[inds]-np.log(ratios);common=norm.mean()
   out=[a@c-y,self.center_reg*(p[pi]-prior),.001*p,self.tie*(norm-common),self.anchor*np.array([common-np.log(reference)])]
   if self.amplitude:
    eff=c[1:].copy()
    for j,k in enumerate(self.kinds):
     if k in ['relu','linear']:eff[j+1]*=np.exp(p[2*j+1])
    out.append(self.amplitude*.01/np.pi*np.sin(np.pi*eff/.01))
   return np.concatenate(out)
  opt=least_squares(fun,np.r_[p0,c0],bounds=(np.r_[np.full(npar,-3),np.full(len(c0),-np.inf)],np.r_[np.full(npar,3),np.full(len(c0),np.inf)]),max_nfev=100,ftol=2e-7,xtol=2e-7,diff_step=1e-4)
  self.p=opt.x[:npar];self.c=opt.x[npar:];self.cost=opt.cost;return self
