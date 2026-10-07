import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
import torch,numpy as np
from hodge_transport import median,Net
p=Path(__file__).parent
loc=torch.tensor([[-1.,0.,2.]],dtype=torch.float64,requires_grad=True);s=torch.full_like(loc,.7,requires_grad=True);prob=torch.tensor([[.2,.5,.3]],dtype=torch.float64,requires_grad=True)
checks={'dynamic_location_implicit_gradcheck':bool(torch.autograd.gradcheck(median,(loc,s,prob),eps=1e-6,atol=3e-5,rtol=3e-4))}
for arm in ('raw','potential'):
    torch.manual_seed(817);net=Net(3,dict(arm=arm,width=8,component_scale=.25),np.zeros(3)).double();torch.nn.init.normal_(net.body[-1].weight)
    pred,_,_=net(torch.randn(4,3,dtype=torch.float64),torch.randn(9,3,dtype=torch.float64),torch.linspace(-1,1,9,dtype=torch.float64));pred.square().mean().backward();checks[arm+'_transport_median_gradient']=bool(all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters()) and net.linear.grad.norm()>0 and net.body[0].weight.grad.norm()>0)
import copy
torch.manual_seed(821);raw=Net(3,dict(arm='raw',width=8,component_scale=.25),np.array([.3,-.1,.2]));potential=copy.deepcopy(raw);potential.c['arm']='potential';q=torch.randn(5,3);memory=torch.randn(9,3);labels=torch.linspace(-1,1,9)
with torch.no_grad():difference=float((raw(q,memory,labels)[0]-potential(q,memory,labels)[0]).abs().max())
checks['initial_integrable_functions_match_float32_tolerance']=difference<2e-6
assert all(checks.values()),checks
p.joinpath('NUMERIC_REPORT.json').write_text(json.dumps(checks,indent=2),'utf-8');print(json.dumps(checks))
