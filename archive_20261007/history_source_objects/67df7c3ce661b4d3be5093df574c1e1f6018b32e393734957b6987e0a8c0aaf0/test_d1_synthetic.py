import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import ctypes,hashlib,json,pathlib,time
import numpy as np
import torch
from torch import nn
from differentiable_world_view import DifferentiableWorldView
from implicit_transfer import head_adjoint_vjp,streamed_head_adjoint_vjp,smooth_cross_value,solve_exact_cross_risk,propose_body_trial,accept_re_solved_transfer,EPSILON,LAMBDA
torch.set_num_threads(1)
torch.manual_seed(261003)
HERE=pathlib.Path(__file__).resolve().parent

def memory_gate():
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('available',ctypes.c_ulonglong),('page',ctypes.c_ulonglong),('available_page',ctypes.c_ulonglong),('virtual',ctypes.c_ulonglong),('available_virtual',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
    s=Status();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    if s.available/2**30<5.9:raise RuntimeError('DEFERRED_RESOURCE')
    return s.available/2**30

class SmallPhysicalMember(nn.Module):
    def __init__(self):
        super().__init__();self.backbone=nn.Linear(2,2);self.median_head=nn.Linear(2,1)
    def forward(self,x):return (3+self.median_head(torch.tanh(self.backbone(x)))).exp()

def actual_graph_fixture():
    experts=[[SmallPhysicalMember().double() for _ in range(19)] for _ in range(3)]
    coef=torch.ones((3,19),dtype=torch.float64)*(.65/19)
    view=DifferentiableWorldView(experts,coef,lambda x:torch.ones((len(x),3),dtype=x.dtype)*90)
    theta=view.clone_initial_theta();x=torch.tensor([[.2,-.3],[-.4,.1]],dtype=torch.float64)
    view.fix_normalization(theta,x,100.)
    a,D=view.physical_anchor_and_head_design(theta,x,view.normalization)
    key=list(theta)[0]
    ga,=torch.autograd.grad(a.sum(),theta[key],retain_graph=True)
    gd,=torch.autograd.grad(D.square().sum(),theta[key],retain_graph=True)
    assert ga.norm()>0 and gd.norm()>0
    # HEAD JVP remains differentiable with respect to BODY; normalize is frozen.
    h=1e-5;direction=torch.ones_like(theta[key]);direction/=direction.norm()
    values=[]
    for sign in (-1,1):
        trial={n:v.detach().clone().requires_grad_(True) for n,v in theta.items()}
        trial[key]=(theta[key].detach()+sign*h*direction).requires_grad_(True)
        aa,DD=view.physical_anchor_and_head_design(trial,x,view.normalization)
        values.append((float(aa.sum().detach()),float(DD.square().sum().detach())))
    finite_anchor=(values[1][0]-values[0][0])/(2*h);finite_design=(values[1][1]-values[0][1])/(2*h)
    exact_anchor=float((ga*direction).sum());exact_design=float((gd*direction).sum())
    assert abs(finite_anchor-exact_anchor)<1e-7
    assert abs(finite_design-exact_design)<1e-3+abs(exact_design)*1e-7
    assert all(theta[n].data_ptr()!=view.frozen[int(n.split('/')[0])][int(n.split('/')[1])]['/'.join(n.split('/')[2:])].data_ptr() for n in theta)
    split=dict(view=lambda t,X:view.physical_anchor_and_head_design(t,X,view.normalization),scale=100.,halves=[
        dict(X=x,time=torch.tensor([102.,105.],dtype=torch.float64)),
        dict(X=-x,time=torch.tensor([104.,101.],dtype=torch.float64))])
    full=head_adjoint_vjp(theta,split)
    stream=streamed_head_adjoint_vjp(theta,split,geometry_vjp=view.geometry_vjp,chunk=1)
    error=max(float((full['gradient'][n]-stream['gradient'][n]).abs().max()) for n in theta)
    stop_error=max(float((full['stopped_gradient'][n]-stream['stopped_gradient'][n]).abs().max()) for n in theta)
    assert error<1e-10 and stop_error<1e-10,(error,stop_error)
    return dict(complete_worlds=3,members_per_world=19,head_rank_per_world=32,head_columns=96,BODY_anchor_gradient_norm=float(ga.norm()),BODY_HEAD_design_gradient_norm=float(gd.norm()),
                anchor_directional_error=abs(finite_anchor-exact_anchor),design_directional_error=abs(finite_design-exact_design),frozen_weights_not_aliased=True,geometry_cache_disabled=True,
                member_streamed_vs_full_implicit_max_error=error,member_streamed_vs_full_stopped_max_error=stop_error,stream_chunk=1)

def surrogate_fixture():
    dtype=torch.float64
    x1=torch.linspace(-1.1,.2,25,dtype=dtype)[:,None]
    x2=torch.linspace(.1,1.3,25,dtype=dtype)[:,None]
    projection=torch.randn((6,96),dtype=dtype)*.06
    def view(theta,x):
        z=x[:,0];b=theta['body']
        latent=torch.tanh(z*(1+b[0])+b[1])
        physical=(3+.15*latent+.08*b[0]*torch.cos(z)).exp()
        anchor=85+.65*physical
        features=torch.stack([torch.ones_like(z),latent,latent.square(),torch.sin(2*latent),physical/20,torch.cos(z+b[1])],1)
        design=20*features@projection
        return anchor,design
    time=lambda x:100+3*torch.sin(2*x[:,0])+1.5*x[:,0].square()+.25*torch.cos(13*x[:,0])
    t1,t2=time(x1),time(x2);scale=float(torch.cat([t1,t2]).mean())
    theta={'body':torch.tensor([.12,-.08],dtype=dtype,requires_grad=True)}
    data=dict(view=view,scale=scale,halves=[dict(X=x1,time=t1),dict(X=x2,time=t2)])
    return theta,data

def run():
    tick=time.monotonic();available=memory_gate()
    theta,data=surrogate_fixture()
    full=head_adjoint_vjp(theta,data)
    stream=streamed_head_adjoint_vjp(theta,data,chunk=7)
    assert torch.allclose(stream['gradient']['body'],full['gradient']['body'],rtol=1e-10,atol=1e-12)
    assert torch.allclose(stream['stopped_gradient']['body'],full['stopped_gradient']['body'],rtol=1e-10,atol=1e-12)
    analytic=full['gradient']['body'];stopped=full['stopped_gradient']['body']
    fd=[];h=1e-4
    for j in range(2):
        values=[]
        for sign in (-1,1):
            b=theta['body'].detach().clone();b[j]+=sign*h
            values.append(smooth_cross_value({'body':b.requires_grad_(True)},data))
        fd.append((values[1]-values[0])/(2*h))
    fd=torch.tensor(fd,dtype=torch.float64)
    assert torch.allclose(analytic,fd,rtol=3e-4,atol=2e-7),(analytic,fd)
    assert (analytic-stopped).norm()>1e-5
    assert all(c['adjoint_residual_linf']<1e-10 for c in full['certificates'])
    before=solve_exact_cross_risk(theta,data)
    trial=propose_body_trial(theta,full['gradient'])
    acceptance=accept_re_solved_transfer(trial,before,data)
    # Independent exact re-solve, not reuse of fitted beta at theta0.
    independent=solve_exact_cross_risk(trial,data)
    assert abs(acceptance['exact_risk_after']-independent['exact_cross_risk'])<1e-12
    assert acceptance['accepted']==(independent['exact_cross_risk']<before['exact_cross_risk']-1e-10)
    stopped_trial=propose_body_trial(theta,full['stopped_gradient'])
    stopped_acceptance=accept_re_solved_transfer(stopped_trial,before,data)
    frozen=accept_re_solved_transfer(theta,before,data)
    assert not frozen['accepted']
    graph=actual_graph_fixture()
    report=dict(status='D1_SYNTHETIC_FULL_IMPLICIT_AND_EXACT_ACCEPTANCE_PASS',head_rank=96,lambda_l2=LAMBDA,epsilon_fixed_before_test=EPSILON,
        full_implicit_gradient=analytic.tolist(),stopped_gradient=stopped.tolist(),centered_finite_difference=fd.tolist(),finite_difference_step=h,
        full_vs_fd_max_error=float((analytic-fd).abs().max()),full_vs_stopped_norm=float((analytic-stopped).norm()),smooth_head_adjoint_certificates=full['certificates'],
        exact_acceptance=acceptance,stopped_exact_acceptance=stopped_acceptance,frozen_exact_acceptance=frozen,
        physical_graph=graph,available_ram_gib=available,seconds=time.monotonic()-tick,real_data_or_teachers_loaded=False,new_teacher_fits=False,
        scientific_benefit_established=False,adapted_BODY_C1_C2_not_honest_OOF=True)
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf-8');print(json.dumps({k:report[k] for k in ['status','full_vs_fd_max_error','full_vs_stopped_norm','seconds']}),flush=True)

if __name__=='__main__':run()
