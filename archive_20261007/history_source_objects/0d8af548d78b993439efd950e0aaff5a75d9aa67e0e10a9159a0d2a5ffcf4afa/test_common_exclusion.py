import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json
from pathlib import Path
import torch
from common_exclusion import validate_boundary, physical_components, serving_time, final_serving_risk, committee_design, normalized_lad_objective
torch.set_num_threads(1)
torch.manual_seed(261003)
dtype = torch.float64
logs = torch.randn(7,3,19,dtype=dtype) * .1 + 3
directions = torch.randn(7,3,19,32,dtype=dtype) * .01
coef = torch.rand(3,19,dtype=dtype) / 19
fixed = torch.ones(7,3,dtype=dtype) * 90
anchor, tangent = physical_components(logs,directions,coef,fixed)
zero = torch.zeros(32,dtype=dtype)
# Independent exp graph JVP, before averaging, against physical tangent.
_, actual_jvp = torch.func.jvp(lambda b: fixed + ((logs + directions@b).exp()*coef).sum(-1),
                              (zero,), (torch.arange(32,dtype=dtype)/32,))
assert torch.allclose(actual_jvp,tangent@(torch.arange(32,dtype=dtype)/32),rtol=1e-12,atol=1e-12)
beta = (torch.randn(3,32,dtype=dtype)*.001).requires_grad_()
rms = torch.ones(3,32,dtype=dtype);mean_time=100.
truth = anchor.mean(1) + torch.tensor([2,-3,4,-2,3,-4,2],dtype=dtype)
risk=final_serving_risk(anchor,tangent,beta,rms,mean_time,truth)
gradient, = torch.autograd.grad(risk,beta)
independent = (anchor + mean_time*((tangent/rms)*beta.unsqueeze(0)).sum(-1)).mean(1)
assert torch.equal(serving_time(anchor,tangent,beta,rms,mean_time),independent)
expected = mean_time*((tangent/rms)*torch.sign(independent-truth)[:,None,None]).sum(0)/3/truth.sum()
assert torch.allclose(gradient,expected,rtol=1e-12,atol=1e-12)
assert torch.allclose(anchor.mean(1)+committee_design(tangent,rms,mean_time)@beta.reshape(-1),independent,rtol=1e-12,atol=1e-12)
penalty_gradient = 2*.003/3*beta
joint_gradient, = torch.autograd.grad(normalized_lad_objective(anchor,tangent,beta,rms,mean_time,truth,'joint'),beta)
assert torch.allclose(joint_gradient,expected+penalty_gradient,rtol=1e-12,atol=1e-12)
branch_outputs = anchor + mean_time*((tangent/rms)*beta.unsqueeze(0)).sum(-1)
own_expected = mean_time*((tangent/rms)*torch.sign(branch_outputs-truth[:,None]).unsqueeze(-1)).sum(0)/3/truth.sum()
own_gradient, = torch.autograd.grad(normalized_lad_objective(anchor,tangent,beta,rms,mean_time,truth,'own'),beta)
assert torch.allclose(own_gradient,own_expected+penalty_gradient,rtol=1e-12,atol=1e-12)
finite=[]
for j in range(96):
    step=torch.zeros(3,32,dtype=dtype);step.reshape(-1)[j]=1e-6
    finite.append((final_serving_risk(anchor,tangent,beta.detach()+step,rms,mean_time,truth)-final_serving_risk(anchor,tangent,beta.detach()-step,rms,mean_time,truth))/(2e-6))
assert torch.allclose(gradient.reshape(-1),torch.stack(finite),rtol=1e-6,atol=1e-10)
branch=dict(teacher_fit_idx=[0,1],preprocessing_fit_idx=[0,1],shift_fit_idx=[0,1],teacher_hold_idx=[2],query_labels_used=False)
assert validate_boundary([0,1,2],[3],[2],[branch]*3)
bad={**branch,'shift_fit_idx':[0,1,2]}
try: validate_boundary([0,1,2],[3],[2],[branch,branch,bad])
except ValueError: pass
else: raise AssertionError('shift target leakage accepted')
report=dict(status='SYNTHETIC_PASS_PROPOSAL_ONLY',physical_exp_jvp_max_error=float((actual_jvp-tangent@(torch.arange(32,dtype=dtype)/32)).abs().max()),
    final_average_risk_gradient_max_error=float((gradient.reshape(-1)-torch.stack(finite)).abs().max()),actual_teacher_fits=False,
    actual_world_integration=False,benefit_established=False)
Path(__file__).with_name('MECHANICAL_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report))
