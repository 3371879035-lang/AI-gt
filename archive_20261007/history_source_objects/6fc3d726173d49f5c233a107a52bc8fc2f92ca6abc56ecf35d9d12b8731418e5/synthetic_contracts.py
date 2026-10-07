"""Synthetic-only graph contracts; no official arrays or checkpoints."""
import copy, json, hashlib, os
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import torch
from source import AggregationOrderNet
torch.set_num_threads(1)
torch.manual_seed(731)
here=Path(__file__).resolve().parent
passed=[]
def check(name, condition):
    if not bool(condition): raise AssertionError(name)
    passed.append(name)
x=torch.randn(12,5,dtype=torch.float64); y=torch.randn(12,1,dtype=torch.float64)
q=torch.randn(4,5,dtype=torch.float64)
a=AggregationOrderNet(5,8,6,True).double(); b=copy.deepcopy(a); b.pool_before_decode=False
check('identical_parameter_keys_and_values', all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict()))
check('exact_zero_parent_residual_origin', torch.equal(a(q,x,y), torch.zeros(4,1,dtype=torch.float64)))
check('exact_common_initial_function', torch.equal(a(q,x,y),b(q,x,y)))
with torch.no_grad(): a.decoder[-1].weight.normal_(); a.decoder[-1].bias.normal_()
b.load_state_dict(a.state_dict())
check('nonlinear_aggregation_order_is_active', (a(q,x,y)-b(q,x,y)).abs().max()>1e-5)
check('query_batch_separability', torch.allclose(a(q,x,y),torch.cat([a(q[i:i+1],x,y) for i in range(4)]),atol=1e-12,rtol=1e-12))
p=torch.randperm(12)
check('support_permutation_invariance_without_ties', torch.allclose(a(q,x,y),a(q,x[p],y[p]),atol=1e-12,rtol=1e-12))
mask=torch.eye(12,dtype=torch.bool)
out,trace=a(x,x,y,mask,True)
check('self_identity_excluded', not torch.equal(trace['indices'],torch.arange(12)[:,None].expand_as(trace['indices'])) and not (trace['indices']==torch.arange(12)[:,None]).any())
for i in range(12):
    yy=y.clone(); yy[i]+=1000
    check('excluded_self_label_'+str(i), torch.equal(a(x[i:i+1],x,y,mask[i:i+1]),a(x[i:i+1],x,yy,mask[i:i+1])))
check('probabilities_normalized', torch.allclose(trace['weights'].sum(1),torch.ones(12,dtype=torch.float64),atol=1e-12,rtol=0))
check('selected_values_finite',torch.isfinite(trace['values']).all())
yy=y.clone().requires_grad_(); a(q,x,yy).square().sum().backward()
check('support_label_path_active',yy.grad.abs().sum()>1e-8)
check('encoder_gradient_active',a.encoder[0].weight.grad.abs().sum()>1e-8)
check('transfer_gradient_active',a.transfer[0].weight.grad.abs().sum()>1e-8)
check('finite_all_gradients',all(v.grad is None or torch.isfinite(v.grad).all() for v in a.parameters()))
direction=torch.randn_like(y); eps=1e-6
analytic=(yy.grad*direction).sum()
fd=(a(q,x,y+eps*direction).square().sum()-a(q,x,y-eps*direction).square().sum())/(2*eps)
check('support_label_gradient_finite_difference',torch.allclose(analytic,fd,atol=1e-7,rtol=1e-6))
linear=copy.deepcopy(a); linear.decoder=torch.nn.Linear(8,1).double()
linear_control=copy.deepcopy(linear);linear_control.pool_before_decode=False
check('affine_decoder_commutes_with_pooling',torch.allclose(linear(q,x,y),linear_control(q,x,y),atol=1e-12,rtol=1e-12))
aa=copy.deepcopy(a); aa.load_state_dict(a.state_dict())
check('state_reconstruction_exact',torch.equal(a(q,x,y),aa(q,x,y)))
try:a(q,x,y,torch.ones(4,12,dtype=torch.bool)); rejected=False
except ValueError:rejected=True
check('all_supports_excluded_fail_closed',rejected)
try:a(q,x,y[:,0]); rejected=False
except ValueError:rejected=True
check('bad_label_shape_fail_closed',rejected)
result=dict(status='SYNTHETIC_GRAPH_CONTRACTS_PASSED',count=len(passed),contracts=passed,source_sha256=hashlib.sha256((here/'source.py').read_bytes()).hexdigest(),synthetic_only=True,new_official_fits=0,scope='No preprocessing/helper/resource/actual-data certification; graph only')
(here/'SYNTHETIC_REPORT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
