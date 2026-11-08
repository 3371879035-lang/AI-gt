"""Finite joint formula selection using original-scale training WMAPE.

Continuous amplitudes are profiled by weighted log-L2 first; this module then
ranks/averages all finite profiles using the actual two-target WMAPE. This is
not the global optimum over unrestricted nonlinear functions or L1 amplitudes.
"""
import numpy as np
from scipy.special import logsumexp
from structure_model import StructureLibrary

class WMAPEStructureLibrary(StructureLibrary):
 def fit(self,X,Y,ref,baseline):
  super().fit(X,Y,ref)
  b=self.basis(X);old=ref.predict(X);score=[]
  for start in range(0,len(self.idx),192):
   ix=self.idx[start:start+192];coef=self.coefs[start:start+192]
   h=np.einsum('nkp,kp->nk',b[:,ix],coef)-old[:,None]
   iron=baseline[:,0,None]*np.exp(h*(.38 if self.target=='time' else 1))
   err=abs(iron-Y[:,0,None]).sum(0)/Y[:,0].sum()
   if self.target=='time':
    pred=baseline[:,1,None]*np.exp(h)
    err+=abs(pred-Y[:,1,None]).sum(0)/Y[:,1].sum()
   else:err+=abs(baseline[:,1]-Y[:,1]).sum()/Y[:,1].sum()
   score.extend((100-50*err).tolist())
  self.profile_scores=np.asarray(score)
  self.fit_report.update(best_profile_train_score=float(self.profile_scores.max()),profile_objective='Original-scale two-target train WMAPE, conditional on log-L2-profiled amplitudes and fixed generated shape parameters')
  return self
 def parameters(self,temperature=0.,edit_penalty=0.):
  criterion=self.profile_scores-edit_penalty*self.changed
  if temperature==0:
   w=np.zeros(len(criterion));w[np.argmax(criterion)]=1.
  else:
   v=criterion/temperature;w=np.exp(v-logsumexp(v))
  beta=np.zeros(len(self.rhs))
  for j in range(self.idx.shape[1]):np.add.at(beta,self.idx[:,j],w*self.coefs[:,j])
  return beta,float(1/np.sum(w*w))
 def frozen(self,temperature,edit_penalty):
  super().frozen(temperature,edit_penalty);del self.profile_scores;return self
