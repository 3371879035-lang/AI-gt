"""Single preimport >=5.9GiB gate; no actual model/checkpoint/data imports."""
import ctypes, json, os, pathlib, sys, time
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent
SNAP=HERE.parent/'actual_snapshot/6d3bb8d1fc6824af065704c29dbf24e185f154ea7a78e70cfc510683515d24ce'
DIGEST='7515ce6114b2161cc2d068d764ce07fe4a58fe11db0002cadf17b8d2d203083b'

def gate():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','pt','pa','vt','va','ex')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)): raise OSError('RAM query')
    return s.available

if __name__ == '__main__':
    available=gate()
    if available < 5.9*1024**3:
        (HERE/'synthetic_result.json').write_text(json.dumps(dict(status='DEFERRED_PREIMPORT_RAM',available_bytes=available)),encoding='utf8')
        sys.exit(0)

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import torch
sys.path.insert(0,str(SNAP))
from differentiable_world_view import DifferentiableWorldView
from implicit_transfer import streamed_head_adjoint_vjp
from parallel_geometry import ParallelGeometry, member_job, admit, worker_memory

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.backbone=torch.nn.Linear(2,2);self.median_head=torch.nn.Linear(2,1)
    def forward(self,x):return self.median_head(torch.tanh(self.backbone(x)))+10

def fixed(x):return torch.full((len(x),3),10.,dtype=torch.float64)

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(3)
    experts=[[Tiny().double() for _ in range(19)] for _ in range(3)]
    view=DifferentiableWorldView(experts,torch.full((3,19),.001,dtype=torch.float64),fixed)
    theta=view.clone_initial_theta();X=torch.randn(4,2,dtype=torch.float64)
    view.fix_normalization(theta,X,10.)
    wa=torch.randn(4,dtype=torch.float64);wd=torch.randn(4,96,dtype=torch.float64)
    started=time.perf_counter();a,r=view.components(theta,X);serial_seconds=time.perf_counter()-started
    serial_vjp=view.geometry_vjp(theta,X,wa,wd)
    result=dict(status='RUNNING',preimport_available_bytes=available,scope='SOURCE_AND_SYNTHETIC_ONLY',actual_checkpoints_loaded=False,actual_labels_loaded=False)
    with ParallelGeometry(view,str(SNAP/'differentiable_world_view.py'),DIGEST,workers=2) as pool:
        started=time.perf_counter();pa,pr=pool.components(theta,X);parallel_seconds=time.perf_counter()-started
        pg=pool.geometry_vjp(theta,X,wa,wd)
        assert torch.equal(a,pa) and torch.equal(r,pr)
        assert all(torch.equal(serial_vjp[n],pg[n]) for n in theta)
        split=dict(view=lambda t,z:view.physical_anchor_and_head_design(t,z,view.normalization),scale=10.,halves=[dict(X=X[:2],time=torch.tensor([10.3,10.1],dtype=torch.float64)),dict(X=X[2:],time=torch.tensor([10.2,10.4],dtype=torch.float64))])
        reference=streamed_head_adjoint_vjp(theta,split,geometry_vjp=view.geometry_vjp,chunk=2)
        candidate=streamed_head_adjoint_vjp(theta,split,geometry_vjp=pool.geometry_vjp,chunk=2)
        for key in ('gradient','stopped_gradient'):
            assert all(torch.equal(reference[key][n],candidate[key][n]) for n in theta)
        assert reference['certificates']==candidate['certificates']
        assert reference['smooth_transfer']==candidate['smooth_transfer']
        assert set(pool.worker_threads)=={1}
        memory=[pool.pool.submit(worker_memory) for _ in range(pool.workers)]
        result['synthetic_worker_memory_observations']=[f.result() for f in memory]
        # Explicit fail closed schema check and spawned worker error propagation.
        import pickle
        error=pool.pool.submit(member_job,pickle.dumps(dict(time=torch.ones(1))))
        try:error.result()
        except ValueError as exc:assert 'labels are forbidden' in str(exc)
        else:raise AssertionError('worker error was swallowed')
        result.update(workers=pool.workers,worker_threads=sorted(set(pool.worker_threads)),bitwise_components=True,bitwise_all_BODY_VJP=True,bitwise_full_implicit_and_stopped=True,identical_head_certificates=True,worker_error_propagation=True,no_label_payload_contract=True,serial_small_geometry_seconds=serial_seconds,parallel_small_geometry_including_spawn_seconds=parallel_seconds,synthetic_speedup_claim=False)
    try:admit(0)
    except ValueError:result['invalid_admission_rejected']=True
    else:raise AssertionError('invalid worker request')
    result['status']='PASS';(HERE/'synthetic_result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
