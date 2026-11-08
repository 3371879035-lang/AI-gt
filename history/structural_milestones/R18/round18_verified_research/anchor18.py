"""Joint finite prior on raw intercept and response amplitudes.
A modeling hypothesis fitted to training labels; not an asserted physical law.
"""
import numpy as np
from itertools import product
from scipy.special import logsumexp
from compact18 import CompactCurve18
class AnchoredCurve18(CompactCurve18):
 def __init__(self,anchor_grid=.01,spout_grid=None,**kw):
  super().__init__(**kw);self.anchor_grid=anchor_grid;self.spout_grid=spout_grid
 def fit(self,X,y,pred,ref,context):
  super().fit(X,y,pred,ref,context)
  widths=[v[0] for v in self.parts];t=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-.38*np.log(y[:,1])
  if self.offset:
   pp=np.log(pred[:,1]) if self.target=='time' else np.log(pred[:,0])-.38*np.log(pred[:,1]);t=t-self.offset*(pp-ref.predict(X))
  # Center the target only numerically; raw intercept retains its lattice prior.
  center_t=t.mean();tc=t-center_t;stored=[];best=np.inf
  for w in widths:
   A=np.c_[np.ones(len(X)),self._basis(X,w)];G=A.T@A;h=A.T@tc;c=np.linalg.solve(G+1e-10*np.eye(len(h)),h);sse=float(np.sum((tc-A@c)**2));best=min(best,sse);c[0]+=center_t
   grids=np.full(len(c),self.grid);grids[0]=self.anchor_grid
   if self.spout_grid is not None:grids[1]=self.spout_grid
   values=np.round(c/grids)*grids+np.array(list(product([-1.,0.,1.],repeat=len(c))))*grids
   err=sse+np.einsum('ni,ij,nj->n',values-c,G,values-c)
   stored.append((w,values,err))
  var=best/max(1,len(t)-len(c));E=np.concatenate([v[2] for v in stored]);lw=-(E-E.min())/(2*var*self.temperature);prob=np.exp(lw-logsumexp(lw));k=0;self.aparts=[]
  for w,values,e in stored:
   wt=prob[k:k+len(e)];k+=len(e);self.aparts.append((w,wt@values))
  self.diagnostics=dict(states=len(prob),anchor_grid=self.anchor_grid,minimum_sse=best,noise=var)
  return self
 def predict_log(self,X):
  return sum(np.c_[np.ones(len(X)),self._basis(X,w)]@c for w,c in self.aparts)
