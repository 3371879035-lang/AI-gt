"""Finite nonlinear structure search with shared sufficient statistics.

All template fitting and structure selection use only fit rows. We optimize the
continuous amplitudes for every finite structure using batched small solves of
one shared Gram matrix. A hard optimum or evidence-weighted average is exported.
Not an implementation of the ETH/3-SAT counting algorithms.
"""
import numpy as np
from itertools import product
from scipy.optimize import least_squares
from scipy.special import logsumexp
from time_shape import TimeShape
from pure_model import TIME,IRON

class StructureLibrary:
 def __init__(self,target='time',center_reg=None,weight_power=0.,library='wide',shape_fit=True):
  self.target=target;self.center_reg=(3 if target=='time' else 30) if center_reg is None else center_reg;self.weight_power=weight_power;self.library=library;self.shape_fit=shape_fit
 def coords(self,X,fit=False):
  a=X[self.cols].values
  if fit:self.mean=a.mean(0);self.std=a.std(0)
  return (a-self.mean)/self.std
 def single(self,z,j,kind,p):
  if j<len(self.main):q=np.exp(p[1])*(z[:,j]-p[0])
  else:q=np.exp(p[0])*(z[:,-2]-p[1])*(z[:,-1]-p[2])+p[3]
  return TimeShape.function(q,kind)
 def fit(self,X,Y,ref):
  import time
  start=time.time();self.main=TIME if self.target=='time' else IRON;self.cols=self.main+(['coal_rate','all_quality'] if self.target=='time' else [])
  z=self.coords(X,True);sp=(X.spout_no.values==2).astype(float);y=np.log(Y[:,1]) if self.target=='time' else np.log(Y[:,0])-.38*np.log(Y[:,1]);wt=Y[:,1 if self.target=='time' else 0]**self.weight_power;wt/=wt.mean();sw=np.sqrt(wt)
  kinds=ref.kinds;ng=len(self.main)+int(self.target=='time');old=ref.predict(X);basefunc=[];self.options=[];columns=[np.ones(len(y)),sp];self.option_meta=[]
  for j in range(ng):
   p0=ref.p[2*j:2*j+2].copy() if j<len(self.main) else ref.p[2*len(self.main):].copy();k0=kinds[j] if j<len(self.main) else ref.pair
   f0=self.single(z,j,k0,p0);r=y-old+ref.c[j+2]*f0
   if k0=='sin':ks=['sin','tanh','erf','atan','rational2','asinh']
   elif k0=='relu':ks=['relu','softplus','smoothrelu','normalrelu','huberrelu','relupow1.5']
   else:ks=[k0]+[k for k in ['tanh','erf','atan','rational2','rational1','asinh'] if k!=k0][:5]
   if self.library=='narrow':ks=ks[:3]
   opts=[]
   for kind in ks:
    prior=np.median(z[:,j]) if j<len(self.main) else np.median(z[:,-2:],0)
    def solve(p):
     f=self.single(z,j,kind,p);a=np.c_[np.ones(len(y)),f];c=np.linalg.solve(a.T@(wt[:,None]*a)+1e-10*np.eye(2),a.T@(wt*r));return f,c
    def fun(p):
     f,c=solve(p);pen=self.center_reg*np.atleast_1d(p[0]-prior if j<len(self.main) else p[1:3]-prior)
     return np.r_[sw*(c[0]+c[1]*f-r),pen,.001*p]
    if kind==k0 or not self.shape_fit:p=p0.copy()
    else:p=least_squares(fun,p0,bounds=(-3,3),max_nfev=70,ftol=2e-7,xtol=2e-7,diff_step=1e-4).x
    f=self.single(z,j,kind,p);mu=f.mean();sd=max(f.std(),.01);f=(f-mu)/sd;idx=len(columns);columns.append(f);opts.append(idx);self.option_meta.append((j,kind,p,mu,sd))
   self.options.append(opts)
  a=np.column_stack(columns);self.gram=a.T@(wt[:,None]*a);self.rhs=a.T@(wt*y);self.yty=np.dot(wt*y,y);self.n=len(y)
  combos=np.array(list(product(*self.options)),dtype=int);idx=np.c_[np.zeros(len(combos),int),np.ones(len(combos),int),combos];g=self.gram[idx[:,:,None],idx[:,None,:]].copy();g+=1e-8*np.eye(g.shape[-1])[None,:,:]
  b=self.rhs[idx];coef=np.linalg.solve(g,b[...,None])[...,0];sse=self.yty-np.einsum('ij,ij->i',coef,b)
  self.sse=sse;self.idx=idx;self.coefs=coef;self.changed=np.sum(combos!=np.array([q[0] for q in self.options])[None,:],axis=1);self.sigma2=np.mean((y-old)**2)
  self.fit_report={'structures':len(combos),'basis_columns':len(columns),'train_rows':len(y),'fit_seconds':time.time()-start,'reference_sse':float(np.sum(wt*(y-old)**2)),'best_library_sse':float(np.min(sse)),'sigma2':float(self.sigma2)}
  self.versions={};return self
 def basis(self,X):
  z=self.coords(X);parts=[np.ones(len(X)),(X.spout_no.values==2).astype(float)]
  for j,k,p,m,s in self.option_meta:parts.append((self.single(z,j,k,p)-m)/s)
  return np.column_stack(parts)
 def parameters(self,temperature=1.,edit_penalty=1.):
  criterion=(self.sse-self.sse.min())/(2*self.sigma2)+edit_penalty*self.changed
  if temperature==0:
   ix=np.argmin(criterion);w=np.zeros(len(criterion));w[ix]=1.
  else:
   val=-criterion/temperature;w=np.exp(val-logsumexp(val))
  beta=np.zeros(len(self.rhs))
  for j in range(self.idx.shape[1]):np.add.at(beta,self.idx[:,j],w*self.coefs[:,j])
  ess=float(1/np.sum(w*w));return beta,ess
 def predict(self,X,temperature=1.,edit_penalty=1.):
  beta,ess=self.parameters(temperature,edit_penalty);return self.basis(X)@beta
 def frozen(self,temperature,edit_penalty):
  self.beta,self.effective_structure_count=self.parameters(temperature,edit_penalty)
  # Inference needs only the basis parameters and averaged coefficients.
  for key in ['gram','rhs','yty','sse','idx','coefs','changed','sigma2']:delattr(self,key)
  self.temperature=temperature;self.edit_penalty=edit_penalty;return self
 def predict_frozen(self,X):return self.basis(X)@self.beta
