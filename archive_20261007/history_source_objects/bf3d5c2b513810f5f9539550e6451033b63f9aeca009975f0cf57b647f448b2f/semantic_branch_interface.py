"""Untrained causal-interface specification; not a worker or gain claim.

OOF and in-fit controls must use identical design and initialization, differing
only in row-excluding versus self-fit semantic branch values/fixed baseline.
Serving is explicitly full-current-fit; the teacher-size mismatch is measured,
not silently called same-teacher serving. All features require fit-only scaling.
"""
import numpy as np,torch
from torch import nn

def semantic_slots(recipe):
 return [(m['tag'],m['seed']) for m in recipe['members']]

def verify_alignment(recipe,teacher_jobs):
 slots=semantic_slots(recipe)
 if len(slots)!=19 or len(set(slots))!=19:raise ValueError('19 unique semantic slots')
 for m in recipe['members']:
  if 'rebuilt_job' in m and teacher_jobs[m['rebuilt_job']]!=recipe['jobs'][m['rebuilt_job']]:raise ValueError('Recipe seed semantic mismatch')
 return slots

class SemanticBranchLogShift(nn.Module):
 """Actual branch recomposition, distinct from a scalar parent-delta decoder.

Baseline is supplied by the bound actual X->baseline model and fit-only shift,
never parent subtraction. Raw/log design preprocessor must fit current fit only.
This class exposes a mechanism, without choosing or running training policy.
 """
 def __init__(self,design_width,coefficients):
  super().__init__();c=np.asarray(coefficients,float)
  if c.shape!=(19,) or (c<=0).any() or abs(c.sum()-.65)>1e-12:raise ValueError('Original19 coefficients')
  self.weight=nn.Parameter(torch.zeros((19,design_width),dtype=torch.float64));self.bias=nn.Parameter(torch.zeros(19,dtype=torch.float64));self.register_buffer('coefficients',torch.tensor(c))
 def forward(self,fit_scaled_design,semantic_log_members,actual_fixed_baseline):
  if semantic_log_members.shape[1]!=19:raise ValueError('Semantic slots')
  log_shift=fit_scaled_design@self.weight.T+self.bias
  return ((semantic_log_members+log_shift).clamp(-25,25).exp()*self.coefficients).sum(1)+actual_fixed_baseline

def paired_control_definition():
 return dict(control='in_fit_semantic_components',intervention='OOF_semantic_components',held_identical=['19 coefficient values','design and dimensionality','raw/log preprocessing rule fit scope','zero log-shift initialization','covariance/L1 actual-risk acceptance','epoch0 inner selection','full-current-fit arbitrary-X serving graph'],vary_only='teacher target self-inclusion and fitted sample size (joint boundary, not separated cause)',prohibited=['cross-fold hidden-neuron coordinate alignment','parentTime differential baseline recovery','deployment teachers','outer query labels/step selection'],status='UNTRAINED_INTERFACE_FOR_CAUSAL_REVIEW_NOT_NEW19_OOF_GATING_CLAIM')
