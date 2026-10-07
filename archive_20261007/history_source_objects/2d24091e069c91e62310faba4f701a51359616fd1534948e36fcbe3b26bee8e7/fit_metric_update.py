"""Prototype: full-fit covariance metric and actual complete L1 acceptance.

Not a worker model or frozen training proposal. Receives only current-fit frozen
hidden features and targets. Preserves all original decoder paths and masks.
"""
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_limits

class FitCovarianceMetric:
 """Positive definite I + empirical A'A/n, exact full features, no PCA."""
 def __init__(self,features,mask,identity=False):
  self.rows=len(features);self.width=features.shape[1];self.groups=[];self.identity=identity
  z=np.asarray(features,float);seen={}
  with threadpool_limits(limits=1):
   for row in np.asarray(mask,bool):
    indices=np.r_[np.flatnonzero(row),self.width];key=tuple(indices.tolist())
    if key not in seen:
     a=np.c_[z[:,row],np.ones(len(z))]
     if identity:factor=None;dual=False
     elif a.shape[1]<=len(a):factor=cho_factor(np.eye(a.shape[1])+a.T@a/len(a),lower=True,check_finite=False);dual=False
     else:factor=cho_factor(len(a)*np.eye(len(a))+a@a.T,lower=True,check_finite=False);dual=True
     seen[key]=(a,factor,dual)
    self.groups.append((indices,*seen[key]))
 def direction(self,weight_gradient,bias_gradient):
  gradient=np.c_[np.asarray(weight_gradient,float),np.asarray(bias_gradient,float)];direction=np.zeros_like(gradient)
  with threadpool_limits(limits=1):
   for i,(indices,a,factor,dual) in enumerate(self.groups):
    g=gradient[i,indices]
    if self.identity:result=g
    elif dual:result=g-a.T@cho_solve(factor,a@g,check_finite=False)
    else:result=cho_solve(factor,g,check_finite=False)
    direction[i,indices]=-result
  return direction[:,:self.width],direction[:,self.width]

def raw_risk(net,features,truth):return (net.forward_features(features)-truth).abs().sum()/truth.sum()

def accept_direction(net,features,truth,dw,db,penalty_weight,slope,initial_fraction=1.):
 """Every trial checks actual complete fit Time risk, never query labels."""
 oldw=net.weight.detach().clone();oldb=net.bias.detach().clone()
 with torch.no_grad():before_raw=float(raw_risk(net,features,truth));before=before_raw+penalty_weight*float(net.displacement_penalty())
 fraction=float(initial_fraction);trials=[];accepted=False
 for trial in range(24):
  with torch.no_grad():
   net.weight.copy_(oldw+fraction*dw);net.bias.copy_(oldb+fraction*db)
   after_raw=float(raw_risk(net,features,truth));after=after_raw+penalty_weight*float(net.displacement_penalty())
  valid=np.isfinite(after) and after_raw<=before_raw+1e-13 and after<=before+1e-4*fraction*slope
  trials.append(dict(fraction=fraction,raw_fit_risk=after_raw,fit_objective=after,accepted=bool(valid)))
  if valid:accepted=True;break
  fraction*=.5
 if not accepted:
  with torch.no_grad():net.weight.copy_(oldw);net.bias.copy_(oldb)
  fraction=0.;after_raw=before_raw;after=before
 return dict(accepted=accepted,fraction=fraction,raw_fit_before=before_raw,raw_fit_after=after_raw,
  objective_before=before,objective_after=after,full_fit_directional_derivative=slope,trials=trials,
  actual_parameter_movement_L2=float(torch.cat([(net.weight.detach()-oldw).reshape(-1),net.bias.detach()-oldb]).norm()))

def full_fit_update(net,features,truth,metric,penalty_weight=.0003):
 if not torch.isfinite(features).all() or not torch.isfinite(truth).all() or (truth<=0).any():raise ValueError('Positive finite fit data')
 net.zero_grad();objective=raw_risk(net,features,truth)+penalty_weight*net.displacement_penalty();objective.backward()
 gw=net.weight.grad.detach().clone();gb=net.bias.grad.detach().clone()
 dw,db=metric.direction(gw.numpy(),gb.numpy());dw=torch.tensor(dw,dtype=torch.float64);db=torch.tensor(db,dtype=torch.float64)
 slope=float((gw*dw).sum()+gb@db)
 if not np.isfinite(slope) or slope>=-1e-20:
  return dict(accepted=False,fraction=0.,stationary_direction=True,full_fit_directional_derivative=slope,actual_parameter_movement_L2=0.)
 return accept_direction(net,features,truth,dw,db,penalty_weight,slope)
