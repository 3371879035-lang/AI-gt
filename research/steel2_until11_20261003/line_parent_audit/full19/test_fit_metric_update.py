"""Synthetic numerical tests only; not validation-guided training."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from torch import nn
from fit_metric_update import FitCovarianceMetric,full_fit_update,accept_direction
HERE=Path(__file__).resolve().parent
class Net(nn.Module):
 def __init__(self,p):
  super().__init__();self.weight=nn.Parameter(torch.zeros((2,p),dtype=torch.float64));self.bias=nn.Parameter(torch.tensor([4.8,4.9],dtype=torch.float64))
  self.register_buffer('initial_weight',self.weight.detach().clone());self.register_buffer('initial_bias',self.bias.detach().clone())
 def forward_features(self,z):return ((z@self.weight.T+self.bias).clamp(-25,25).exp()).mean(1)
 def displacement_penalty(self):return ((self.weight-self.initial_weight).square().sum()+(self.bias-self.initial_bias).square().sum())/2
def run():
 torch.set_num_threads(1);rng=np.random.default_rng(55);z=rng.normal(size=(18,30));z[:,1:8]=z[:,[0]];mask=np.ones((2,30),bool);g=rng.normal(size=(2,30));b=rng.normal(size=2)
 metric=FitCovarianceMetric(z,mask);dw,db=metric.direction(g,b);a=np.c_[z,np.ones(len(z))];m=np.eye(a.shape[1])+a.T@a/len(a)
 assert np.max(abs(np.c_[dw,db]@m+np.c_[g,b]))<1e-10
 checks=['dual_Woodbury_preconditioner_equals_full_positive_definite_covariance_solve_without_rank_truncation']
 mask=np.zeros((2,30),bool);mask[0,:10]=True;mask[1,10:]=True;metric=FitCovarianceMetric(z,mask);dw,db=metric.direction(g,b)
 assert (dw[~mask]==0).all()
 checks.append('block_control_preconditioning_preserves_exact_offdiagonal_zero_mask')
 tz=torch.tensor(z,dtype=torch.float64);truth=torch.tensor(140.+5.*z[:,0],dtype=torch.float64);net=Net(30);metric=FitCovarianceMetric(z,np.ones((2,30),bool));steps=[]
 for _ in range(3):steps.append(full_fit_update(net,tz,truth,metric))
 assert all(row['accepted'] and row['raw_fit_after']<=row['raw_fit_before']+1e-13 and row['actual_parameter_movement_L2']>0 for row in steps)
 checks.append('actual_complete_fit_risk_decreases_with_nonzero_updates_not_epoch_zero_fallback')
 net=Net(30);slope=-1.;badw=torch.zeros_like(net.weight);badb=torch.ones_like(net.bias)*5.
 row=accept_direction(net,tz,truth,badw,badb,.0003,slope,initial_fraction=1.)
 assert row['trials'][0]['raw_fit_risk']>row['raw_fit_before'] and not row['trials'][0]['accepted']
 if row['accepted']:assert row['raw_fit_after']<=row['raw_fit_before']
 else:assert torch.equal(net.bias,net.initial_bias)
 checks.append('overshooting_first_candidate_rejected_by_complete_raw_fit_target_rule_and_backtracking_or_exact_restore')
 report=dict(status='PASS',passed=len(checks),run=len(checks),checks=checks,synthetic_not_scientific_result=True,
  source_sha256=hashlib.sha256((HERE/'fit_metric_update.py').read_bytes()).hexdigest(),steps=steps)
 (HERE/'FIT_METRIC_TEST_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps({k:v for k,v in report.items() if k!='steps'},indent=2))
if __name__=='__main__':run()
