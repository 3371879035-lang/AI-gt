"""Joint shared-amplitude constraint plus local lattice posterior.
Time's oppositely signed erf/atan amplitudes share one coefficient. The discrete
spout coefficient can use a coarser grid; its value is still learned in-fold.
"""
import numpy as np
from itertools import product
from scipy.special import logsumexp
from lattice17 import LatticePosterior17

class TiedLattice17(LatticePosterior17):
 def __init__(self,shape='lattice',grid=.005,spread=0,spoutfactor=1,offset=True):
  super().__init__(target='time',shape=shape,grid=grid,spread=spread,offset=offset);self.spoutfactor=spoutfactor
 def design(self,X):
  a=super().design(X)
  return np.c_[a[:,0],a[:,1],a[:,2]-a[:,5],a[:,3],a[:,4],a[:,6]]
 def posterior(self):
  if self.grid==0:self.coef=self.mu.copy();self.diagnostics=dict(continuous=True,shared_amplitude=True);return self
  q=len(self.mu);grids=np.full(q,self.grid);grids[0]*=self.spoutfactor;tau=grids*self.spread;centers=np.round(self.mu/grids)*grids
  atoms=np.array(list(product(*[centers[j]+grids[j]*np.arange(-2,3) for j in range(q)])))
  S=self.V+np.diag(tau*tau);diff=atoms-self.mu;inv=np.linalg.inv(S);logw=-.5*np.einsum('ni,ij,nj->n',diff,inv,diff);wt=np.exp(logw-logsumexp(logw))
  self.coef=self.mu+(self.V@inv)@(wt@atoms-self.mu);self.diagnostics=dict(shared_amplitude=True,atoms=len(atoms),grids=grids.tolist(),mu=self.mu.tolist(),coef=self.coef.tolist(),widths=self.widths.tolist());return self
