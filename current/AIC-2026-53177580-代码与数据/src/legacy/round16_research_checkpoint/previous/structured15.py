"""Fold-local response generator with parameter-sharing hypotheses.
No validation labels or sample identifiers enter fit. Unlabelled context matches R13/14.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf
from scipy.stats import trim_mean

class StructuredGenerator:
 def __init__(self,target='time',width='shared',centers='median',center_reg=30.,amp_reg=0.,tie_amp=0.,grid=.2,offset=False,loss='linear',strength=0.):
  self.target=target;self.width=width;self.centers=centers;self.center_reg=center_reg;self.amp_reg=amp_reg;self.tie_amp=tie_amp;self.grid=grid;self.offset=offset;self.loss=loss;self.strength=strength
 def coordinates(self,X):return (X[self.columns].to_numpy()-self.loc)/self.scl
 def expand(self,p):
  # widths are linked in input-context coordinates, unlike the old train-scale tie.
  n=len(self.kinds)
  if self.width=='free': w=p[:n+int(self.target=='time')]
  elif self.width=='shared': w=np.log(self.ratios)+p[0]
  elif self.width=='fixed': w=np.log(self.ratios)
  else: raise ValueError(self.width)
  c=p[self.nw:];return w,c
 def design(self,z,sp,p):
  w,c=self.expand(p);n=len(self.kinds);a=[np.ones(len(z)),sp]
  for j,k in enumerate(self.kinds):
   q=np.exp(w[j])*(z[:,j]-c[j])
   a.append(erf(q) if k=='erf' else np.tanh(q) if k=='tanh' else np.arctan(q) if k=='atan' else np.maximum(q,0) if k=='relu' else np.sin(q))
  if self.target=='time': a.append(np.tanh(np.exp(w[-1])*(z[:,-2]-c[-2])*(z[:,-1]-c[-1])))
  return np.column_stack(a)
 def fit(self,X,y,ref,context,offset_pred=None):
  self.kinds=list(ref.kinds);n=len(self.kinds);self.columns=list(ref.features)+(['coal_rate','all_quality'] if self.target=='time' else [])
  allx=context[self.columns].to_numpy();self.scl=allx.std(0)
  self.loc=np.median(allx,axis=0)
  if self.centers=='huber':
   mid=self.loc.copy();mad=1.4826*np.median(abs(allx-mid),axis=0)
   for _ in range(100):
    z=(allx-self.loc)/mad;wt=np.minimum(1.,.5/np.maximum(abs(z),1e-12));v=(wt*allx).sum(0)/wt.sum(0)
    if abs((v-self.loc)/mad).max()<1e-10:break
    self.loc=v
  if self.centers=='trim':self.loc=trim_mean(allx,.35,axis=0)
  scales=np.exp(ref.p[1:2*n:2])*self.scl[:n]/ref.std[:n]
  if self.target=='time':scales=np.r_[scales,np.exp(ref.p[2*n])*np.prod(self.scl[-2:]/ref.std[-2:])]
  self.ratios=np.maximum(self.grid,np.round(scales/self.grid)*self.grid)
  if self.target=='time':
   common=np.median(scales[[0,1,3]])
   self.ratios[[0,1,3]]=round(common/self.grid)*self.grid
   self.ratios[2]=1.
   self.ratios[-1]=1.5*self.ratios[0]
  self.nw={'free':len(scales),'shared':1,'fixed':0}[self.width]
  init=np.r_[np.log(scales) if self.width=='free' else np.zeros(self.nw),np.zeros(len(self.columns))]
  t=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-.38*np.log(y[:,1])
  self.off_train=None
  if self.offset:
   tt=np.log(offset_pred[:,1]) if self.target=='time' else np.log(offset_pred[:,0])-.38*np.log(offset_pred[:,1])
   self.off_train=tt-ref.predict(X);t=t-self.off_train
  z=self.coordinates(X);sp=(X.spout_no.to_numpy()==2).astype(float);a=self.design(z,sp,init)
  cc=np.linalg.lstsq(a,t,rcond=None)[0];np_=len(init)
  def fun(pc):
   p=pc[:np_];c=pc[np_:];w,cen=self.expand(p);r=[self.design(z,sp,p)@c-t,self.center_reg*cen,.001*p]
   if self.strength:r.append(self.strength*(w-np.log(self.ratios)))
   if self.amp_reg:
    am=c[1:].copy()
    if self.target=='time':am[3]*=np.exp(w[2])
    r.append(self.amp_reg*.01/np.pi*np.sin(np.pi*am/.01))
   if self.tie_amp and self.target=='time':r.append(self.tie_amp*np.array([c[2]+c[5]]))
   return np.concatenate(r)
  opt=least_squares(fun,np.r_[init,cc],max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-9,bounds=(np.r_[np.full(np_,-2.),np.full(len(cc),-np.inf)],np.r_[np.full(np_,2.),np.full(len(cc),np.inf)]),loss=self.loss,f_scale=.04)
  self.p=opt.x[:np_];self.c=opt.x[np_:];self.diagnostics={'widths':np.exp(self.expand(self.p)[0]).tolist(),'ratios':self.ratios.tolist(),'coefficients':self.c.tolist(),'centers':self.expand(self.p)[1].tolist(),'cost':float(opt.cost),'nfev':opt.nfev}
  return self
 def predict(self,X):return self.design(self.coordinates(X),(X.spout_no.to_numpy()==2).astype(float),self.p)@self.c
