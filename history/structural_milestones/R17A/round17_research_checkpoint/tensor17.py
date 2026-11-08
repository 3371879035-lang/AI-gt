"""Low-rank cross-response interactions, including structured third-order bases.
Each target is fitted only to supplied training labels. Spectral shrinkage uses
fixed iteration budgets; no claim of certified optimum is made.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from copy import deepcopy
from anova17 import Coordinates17,signal_transform
from pair16 import PairDerivativeCorrection

class TensorInteraction17:
 def __init__(self,mode='derivative_response',penalty=.001,signal='mean',coupled=False,iterations=180):
  self.mode=mode;self.penalty=penalty;self.signal=signal;self.coupled=coupled;self.iterations=iterations
 def prepare(self,X,time,iron):
  self.response=Coordinates17('response').fit(X,time,iron);self.core=Coordinates17('core').fit(X,time,iron);self.derivative=Coordinates17('derivative').fit(X,time,iron)
  self.pair=PairDerivativeCorrection(mode='curvature');self.pair.ref=deepcopy(time);self.pair.columns=self.core.columns;self.pair.input_scale=StandardScaler().fit(X[self.core.columns])
  # use only 10 local curve quantities, not the full cross-product expansion
  self.pscale=StandardScaler().fit(self.pair.raw(X)[:,:10])
  self.polynomial=PolynomialFeatures(2,include_bias=False,interaction_only=True)
  self.polynomial.fit(self.response.transform(X))
  ar,br=self.rawcoords(X);self.ascaler=StandardScaler().fit(ar);self.bscaler=StandardScaler().fit(br)
  a=np.clip(self.ascaler.transform(ar),-5,5);b=np.clip(self.bscaler.transform(br),-5,5)
  self.da=a.shape[1];self.db=b.shape[1];A=self.design(a,b);self.avg=A.mean(0);return A-self.avg
 def rawcoords(self,X):
  r=self.response.transform(X);d=self.derivative.transform(X);p=np.clip(self.pscale.transform(self.pair.raw(X)[:,:10]),-5,5)
  if self.mode=='derivative_response':return np.c_[d,p],r
  if self.mode=='derivative_pair_response':return d,self.polynomial.transform(r)
  if self.mode=='pair_response':return p,self.polynomial.transform(r)
  if self.mode=='nonlinear_core':
   z=self.core.transform(X);return np.c_[z,np.tanh(z)],np.c_[z,np.tanh(z)]
  raise ValueError(self.mode)
 def design(self,a,b):return np.einsum('ni,nj->nij',a,b).reshape(len(a),-1)/np.sqrt(a.shape[1]*b.shape[1])
 def basis(self,X):
  a,b=self.rawcoords(X);a=np.clip(self.ascaler.transform(a),-5,5);b=np.clip(self.bscaler.transform(b),-5,5);return self.design(a,b)-self.avg
 def fit_matrix(self,A,r,penalty=None):
  lam=self.penalty if penalty is None else penalty;G=A.T@A/len(A);B=A.T@r/len(A)
  # A power iteration bounds largest eigenvalue to numerical tolerance. Check final estimate conservatively.
  vv=np.ones(len(G))/np.sqrt(len(G))
  for _ in range(50):v=G@vv;vv=v/max(np.linalg.norm(v),1e-15)
  L=float(vv@G@vv)*1.01+1e-8
  w=np.zeros_like(B);u=w.copy();t=1.
  for it in range(self.iterations):
   V=u-(G@u-B)/L;wn=np.empty_like(w);ranks=[]
   for k in range(r.shape[1]):
    a,s,b=np.linalg.svd(V[:,k].reshape(self.da,self.db),full_matrices=False);s=np.maximum(s-lam/L,0);wn[:,k]=((a*s)@b).ravel();ranks.append(int((s>1e-7).sum()))
   tt=(1+np.sqrt(1+4*t*t))/2;u=wn+(t-1)/tt*(wn-w);err=np.max(abs(wn-w));w=wn;t=tt
   if err<1e-8:break
  self.coef=w;self.diagnostics=dict(iterations=it+1,ranks=ranks,dimensions=[self.da,self.db],lipschitz=L);return self
 def fit(self,X,y,pred,time,iron):
  A=self.prepare(X,time,iron);r=np.log(y/pred)
  if self.coupled:r[:,0]-=.38*r[:,1]
  return self.fit_matrix(A,signal_transform(r,self.signal))
 def predict(self,X):
  out=self.basis(X)@self.coef
  if self.coupled:out[:,0]+=.38*out[:,1]
  return out
