"""Root-gated real64 fit-X-only D1 physical/streamed-gradient benchmark.

No dataset target member is accessed. Gradient fixture targets are explicitly
teacher-derived synthetic perturbations, not C/B/outer observations.
"""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import ctypes,json,pathlib,time,traceback
class _PreImportMemory(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('available',ctypes.c_ulonglong),('page',ctypes.c_ulonglong),('available_page',ctypes.c_ulonglong),('virtual',ctypes.c_ulonglong),('available_virtual',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
_memory=_PreImportMemory();_memory.length=ctypes.sizeof(_memory)
if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_memory)):raise OSError('pre-import RAM query')
if _memory.available/2**30<5.9:raise RuntimeError('DEFERRED_RESOURCE_PRE_IMPORT')
import numpy as np
import psutil
import torch
from actual_loader import HERE,STORE,DATA,ROOT,SERVICE,load_bound_stage,sha,read,storage
from implicit_transfer import streamed_head_adjoint_vjp
torch.set_num_threads(1)

def resource_gate(enforce=True):
    storage();m=psutil.virtual_memory().available/2**30;cores=os.cpu_count();used=psutil.cpu_percent(interval=.3)/100*cores
    if enforce and m<5.9:raise RuntimeError('DEFERRED_RESOURCE')
    return dict(available_ram_gib=m,logical_cores=cores,used_cpu_cores=used,own_threads=1,reserve_ram_gib=5,reserve_cpu_cores=0,measurement_enforced=enforce)

def save(name,data):
    path=(STORE/name).resolve()
    if STORE not in path.parents:raise ValueError('output outside own D1 store')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n','utf-8')

def run():
    gate=read(STORE/'ROOT_64X_ENGINEERING_REVIEW.json')
    if gate['status']!='APPROVED_REAL64_X_ONLY_D1_ENGINEERING':raise ValueError('root64X source gate')
    for name,digest in gate['source_files'].items():
        if sha(HERE/name)!=digest:raise ValueError('reviewed64 source changed '+name)
    resources=resource_gate();tick=time.monotonic()
    with np.load(DATA/'dataset.npz',allow_pickle=False) as z:X=z['X'].astype(float);names=z['names'].tolist() # Never z['y'].
    with np.load(DATA/'parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        a=z['selection_train_idx'].astype(int);b=z['selection_valid_idx'].astype(int)
    if len(a)<64:raise ValueError('need64 fit feature rows')
    config=dict(arm='joint',fit_idx=a.tolist(),query_idx=b.tolist())
    stage=load_bound_stage(config,X[a],X[b],names)
    fixture_X=torch.tensor(X[a[:64]],dtype=torch.float64)
    parity=stage.parity(fixture_X)
    if not parity['anchor']['compatible_1e_3'] or not parity['physical_HEAD_JVP']['compatible_1e_3']:raise ValueError('P1 function incompatibility')
    stage.fix_initial_geometry(fixture_X,100.,chunk=16)
    with torch.no_grad():base=stage.view.anchor_only(stage.theta0,fixture_X)
    synthetic_time=base+torch.sin(torch.arange(64,dtype=torch.float64))
    split=dict(view=lambda theta,x:stage.view.physical_anchor_and_head_design(theta,x,stage.view.normalization),scale=100.,halves=[
        dict(X=fixture_X[:32],time=synthetic_time[:32]),dict(X=fixture_X[32:],time=synthetic_time[32:])])
    gradient=streamed_head_adjoint_vjp(stage.theta0,split,geometry_vjp=stage.view.geometry_vjp,chunk=16)
    full_norm=float(torch.sqrt(sum(v.square().sum() for v in gradient['gradient'].values())))
    stop_norm=float(torch.sqrt(sum(v.square().sum() for v in gradient['stopped_gradient'].values())))
    difference=float(torch.sqrt(sum((gradient['gradient'][n]-gradient['stopped_gradient'][n]).square().sum() for n in stage.theta0)))
    stage.teacher_hash_backstop();final_resource=resource_gate(enforce=False)
    report=dict(status='REAL64_X_ONLY_D1_STREAM_ENGINEERING_PASS_NOT_LEARNING',fit_row_indices=a[:64].tolist(),actual_targets_loaded=False,
        teacher_derived_synthetic_fixture=True,fixture_target_formula='original physical anchor + sin(local_row_index)',fixture_mean_scale=100.,
        parity=parity,full_gradient_norm=full_norm,stopped_gradient_norm=stop_norm,full_minus_stopped_norm=difference,
        adjoint_certificates=gradient['certificates'],stream_chunk=16,numerical_global_heads=True,exact_member_streamed_mixed_VJP=True,
        actual_BODY_updated=False,teacher_fits=False,teacher_artifacts=stage.view.provenance['actual_artifacts'],initial_resources=resources,final_resources=final_resource,
        seconds=time.monotonic()-tick,source_files=gate['source_files'],root_review_sha256=sha(STORE/'ROOT_64X_ENGINEERING_REVIEW.json'),benefit_established=False)
    save('REAL64_X_ENGINEERING_REPORT.json',report);print(json.dumps({k:report[k] for k in ['status','full_gradient_norm','full_minus_stopped_norm','seconds']}),flush=True)

if __name__=='__main__':
    try:run()
    except Exception as exc:
        save('REAL64_X_ENGINEERING_ERROR.json',dict(status='INVALID_REAL64_X_ENGINEERING',error=str(exc),traceback=traceback.format_exc(),actual_targets_loaded=False))
        raise
