"""Generated tensor contracts only. No datasets, weights, parent checkpoints or training."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
import ctypes,time,json,hashlib,importlib.util
from pathlib import Path
O=Path(__file__).resolve().parents[1]; OUT=O/'engineering/TENSOR_CONTRACT_REPORT.json'
class MS(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('avail',ctypes.c_ulonglong),('tp',ctypes.c_ulonglong),('ap',ctypes.c_ulonglong),('tv',ctypes.c_ulonglong),('av',ctypes.c_ulonglong),('ex',ctypes.c_ulonglong)]
def ram():
 m=MS();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.avail/2**30
def clocks():
 a,b,c=ctypes.c_ulonglong(),ctypes.c_ulonglong(),ctypes.c_ulonglong();assert ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(a),ctypes.byref(b),ctypes.byref(c));return a.value,b.value+c.value
r=ram();i0,t0=clocks();time.sleep(.3);i1,t1=clocks();logical=os.cpu_count();busy=logical*(1-(i1-i0)/(t1-t0));cap=min(20,logical-2)
record=dict(admission=dict(free_gib=r,busy_cores=busy,logical=logical,cap=cap,reserve=2,additional=1),actual_fits=0,target_decodes=0,model_loads=0)
if r<5.9 or busy+1>cap:
 record.update(status='DEFERRED_BEFORE_NUMERICAL_IMPORT',checks_run=0);OUT.write_text(json.dumps(record,indent=2));print(json.dumps(record));raise SystemExit(0)
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def checkram():
 v=ram()
 if v<5:raise RuntimeError('Own contract runtime freeRAM below5GiB')
 return v
checks={}
def check(name,ok):
 checkram();checks[name]=bool(ok)
 if not ok:raise AssertionError(name)
def load(path,name):
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
N=load(O/'source.py','owned_cross').CrossMomentNet
B=load(O.parent/'frozen_latent_pool_4625761bb856/source.py','old_pool_reference').AggregationOrderNet
torch.manual_seed(2026100307);control=N(4,width=48,neighbors=4,cross_moment_active=False).double()
torch.manual_seed(2026100307);active=N(4,width=48,neighbors=4,cross_moment_active=True).double()
torch.manual_seed(2026100307);base=B(4,width=48,neighbors=4,pool_before_decode=True).double()
check('same_stored_parameters_init',all(torch.equal(v,active.state_dict()[k]) for k,v in control.state_dict().items()))
check('original_shared_init',all(torch.equal(v,control.state_dict()[k]) for k,v in base.state_dict().items()))
check('same_stored_capacity',sum(p.numel() for p in active.parameters())==sum(p.numel() for p in control.parameters()))
record['gate_coefficients']=48;record['stored_parameters']=sum(p.numel() for p in control.parameters())
g=torch.Generator().manual_seed(88);x=torch.randn(7,4,generator=g,dtype=torch.float64);q=torch.randn(2,4,generator=g,dtype=torch.float64);y=torch.randn(7,1,generator=g,dtype=torch.float64);mask=torch.zeros(2,7,dtype=torch.bool);mask[:,0]=True
pa,ta=active(q,x,y,mask,True);pc,tc=control(q,x,y,mask,True)
check('default_return_tensor',isinstance(active(q,x,y,mask),torch.Tensor))
check('trace_return_tuple',isinstance(active(q,x,y,mask,True),tuple) and isinstance(ta,dict))
check('exact_zero_served_correction',torch.equal(pa,torch.zeros_like(pa)))
check('zero_gate_exact_latent',torch.equal(ta['latent'],tc['latent']))
check('original_pool_control_exact',torch.equal(pc,base(q,x,y,mask)))
check('masked_support_indices',not (ta['indices']==0).any())
active.zero_grad();pa.sum().backward();check('initial_gate_gradient_zero',active.cross_gate.grad.abs().max()==0)
# Manually set generated head weights, not optimization/training or persisted weights.
with torch.no_grad():
 for m in [active,control,base]:m.decoder[-1].weight.fill_(.03)
check('original_control_after_head_activation',torch.equal(control(q,x,y,mask),base(q,x,y,mask)))
check('both_zero_gate_after_head_same_function',torch.equal(active(q,x,y,mask),control(q,x,y,mask)))
active.zero_grad();active(q,x,y,mask).sum().backward();check('staged_gate_nonzero_gradient',active.cross_gate.grad.abs().max()>1e-12)
control.zero_grad();control(q,x,y,mask).sum().backward();check('masked_gate_gradient_zero',control.cross_gate.grad.abs().max()==0)
with torch.no_grad():active.cross_gate.fill_(.2)
yg=y.clone().requires_grad_(True);active(q,x,yg,mask).sum().backward();check('excluded_label_zero_gradient',torch.equal(yg.grad[0],torch.zeros_like(yg.grad[0])))
y2=y.clone();y2[0]=900.;check('excluded_label_exact_zero_dependency',torch.equal(active(q,x,y,mask),active(q,x,y2,mask)))
_,tr=active(q,x,y,mask,True);check('bounded_cross_moment',tr['cross_moment'].abs().max()<=1+1e-12)
# FD away from ties; explicitly verify neighborhood remains identical for perturbations.
fd=[]
for name,idx in [('cross_gate',(0,)),('key.weight',(0,0)),('label.weight',(0,0)),('transfer.0.weight',(0,0))]:
 p=dict(active.named_parameters())[name];active.zero_grad();v=active(q,x,y,mask).sum();v.backward();ad=float(p.grad[idx]);old=float(p[idx]);vals=[];ids=[];h=1e-5
 for sign in [1,-1]:
  with torch.no_grad():p[idx]=old+sign*h
  out,t=active(q,x,y,mask,True);vals.append(float(out.detach().sum()));ids.append(t['indices'])
 with torch.no_grad():p[idx]=old
 numerical=(vals[0]-vals[1])/(2*h);err=abs(ad-numerical)
 check('fd_'+name,err<2e-8+2e-5*abs(ad) and torch.equal(ids[0],ids[1]) and torch.equal(ids[0],tr['indices']))
 fd.append(dict(parameter=name,analytic=ad,numerical=numerical,error=err,neighborhood_unchanged=True))
# Equal marginals, differing association: tensor kernel; not claiming arbitrary trained encoder has equal marginals.
w=torch.tensor([.5,.5],dtype=torch.float64);u=torch.tensor([-.75,.75],dtype=torch.float64);v=torch.tensor([-.5,.5],dtype=torch.float64)
def covariance(u,v):return (w*(u-(w*u).sum())*(v-(w*v).sum())).sum()
check('equal_marginals',torch.equal((w*u).sum(),(w*u.flip(0)).sum()))
check('association_distinguishes_equal_marginals',covariance(u,v)!=covariance(u.flip(0),v))
record.update(status='PASS_GENERATED_TENSOR_ONLY',checks=checks,checks_run=len(checks),fd=fd,runtime_free_gib=checkram(),native_threads=torch.get_num_threads(),source_sha256=hashlib.sha256((O/'source.py').read_bytes()).hexdigest(),remaining='No actual adapter fit/data/cold or full fit preprocessing pipeline tested. Frozen original graph imported as source only, never model checkpoint.')
OUT.write_text(json.dumps(record,indent=2));print(json.dumps(dict(status=record['status'],checks_run=len(checks),ram=r,source_sha256=record['source_sha256'])))

