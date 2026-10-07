"""One short preimport RAM gate; synthetic dynamic factory only."""
import ctypes, hashlib, json, os, pathlib, sys, time
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent
SNAP=HERE.parent/'actual_snapshot/6d3bb8d1fc6824af065704c29dbf24e185f154ea7a78e70cfc510683515d24ce'
DIGEST='7515ce6114b2161cc2d068d764ce07fe4a58fe11db0002cadf17b8d2d203083b'

def gate():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','pt','pa','vt','va','ex')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.available

if __name__=='__main__':
    available=gate()
    if available<5.9*1024**3:
        (HERE/'source_factory_result.json').write_text(json.dumps(dict(status='DEFERRED_PREIMPORT_RAM',available_bytes=available)),encoding='utf8');sys.exit(0)
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import torch
sys.path.insert(0,str(SNAP))
from differentiable_world_view import DifferentiableWorldView
from implicit_transfer import streamed_head_adjoint_vjp
from source_factory_parallel import bound_source, make_descriptors, SourceParallelGeometry, resident_job, tensor_hash

def fixed(x):return torch.full((len(x),3),10.,dtype=torch.float64)

class PureTransform:
    def __init__(self):
        self.columns=[0,1];self.center=torch.tensor([.1,-.2],dtype=torch.float64);self.scale=torch.tensor([1.1,.9],dtype=torch.float64);self.dtype=torch.float64
    def __call__(self,x):return ((x[:,self.columns].to(torch.float64)-self.center)/self.scale).to(self.dtype)

def main():
    import numpy as np, types, pickle
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    source,digest=bound_source('synthetic_dynamic_fixture');module=types.ModuleType('_synthetic_dynamic_parent');exec(compile(source,'<synthetic-fixture>','exec'),module.__dict__)
    recipe={'input_features':['left','right']};names=['left','right']
    experts=[[module._model(2,np.ones((2,2)),[1],recipe,b*19+o).double() for o in range(19)] for b in range(3)]
    try:pickle.dumps(experts[0][0])
    except (AttributeError,pickle.PicklingError):pass
    else:raise AssertionError('fixture must reproduce dynamic class pickle blocker')
    transforms=[[PureTransform() for _ in range(19)] for _ in range(3)]
    view=DifferentiableWorldView(experts,torch.full((3,19),.001,dtype=torch.float64),fixed,transforms)
    theta=view.clone_initial_theta();torch.manual_seed(9);X=torch.randn(4,2,dtype=torch.float64)
    view.fix_normalization(theta,X,10.)
    recipes=[[recipe for _ in range(19)] for _ in range(3)];seeds=[[b*19+o for o in range(19)] for b in range(3)];ids=[['synthetic_dynamic_fixture']*19 for _ in range(3)]
    descriptors=make_descriptors(view,recipes,seeds,names,ids)
    wa=torch.randn(4,dtype=torch.float64);wd=torch.randn(4,96,dtype=torch.float64)
    started=time.perf_counter();a,r=view.components(theta,X);serial_seconds=time.perf_counter()-started
    gradient=view.geometry_vjp(theta,X,wa,wd)
    result=dict(status='RUNNING',preimport_available_bytes=available,scope='SOURCE_AND_SYNTHETIC_ONLY',actual_factory_instantiated=False,actual_checkpoints_loaded=False,actual_labels_loaded=False,dynamic_class_pickle_blocker_reproduced=True)
    with SourceParallelGeometry(view,descriptors,str(SNAP/'differentiable_world_view.py'),DIGEST,workers=2) as pool:
        started=time.perf_counter();pa,pr=pool.components(theta,X);cold=time.perf_counter()-started
        assert torch.equal(a,pa) and torch.equal(r,pr)
        initial=pool.status();assert sum(s['reconstructions'] for s in initial)==57
        started=time.perf_counter();pa,pr=pool.components(theta,X);warm=time.perf_counter()-started
        assert torch.equal(a,pa) and torch.equal(r,pr)
        warm_status=pool.status();assert [(s['reconstructions'],s['revision_updates']) for s in warm_status]==[(s['reconstructions'],s['revision_updates']) for s in initial]
        pg=pool.geometry_vjp(theta,X,wa,wd);assert all(torch.equal(gradient[n],pg[n]) for n in theta)
        split=dict(view=lambda t,z:view.physical_anchor_and_head_design(t,z,view.normalization),scale=10.,halves=[dict(X=X[:2],time=torch.tensor([10.3,10.1],dtype=torch.float64)),dict(X=X[2:],time=torch.tensor([10.2,10.4],dtype=torch.float64))])
        reference=streamed_head_adjoint_vjp(theta,split,geometry_vjp=view.geometry_vjp,chunk=2)
        candidate=streamed_head_adjoint_vjp(theta,split,geometry_vjp=pool.geometry_vjp,chunk=2)
        for key in ('gradient','stopped_gradient'):assert all(torch.equal(reference[key][n],candidate[key][n]) for n in theta)
        assert reference['certificates']==candidate['certificates'] and reference['smooth_transfer']==candidate['smooth_transfer']
        trial={n:t.detach().clone().requires_grad_(True) for n,t in theta.items()};first=next(iter(trial));trial[first]=(trial[first]+.003).detach().requires_grad_(True)
        ta,tr=view.components(trial,X);pta,ptr=pool.components(trial,X);assert torch.equal(ta,pta) and torch.equal(tr,ptr)
        revised=pool.status();assert sum(s['revision_updates'] for s in revised)==58
        assert sum(s['reconstructions'] for s in revised)==57
        d=descriptors[0];body={n:trial[f'0/0/{n}'].detach().clone() for n in d['frozen'] if n.startswith('backbone.')}
        p=dict(branch=0,ordinal=0,descriptor_sha256=d['descriptor_sha256'],body_revision='0'*64,body=body,X=X,normalization=view.normalization,anchor_weights=None,design_weights=None)
        future=pool.pools[0].submit(resident_job,pickle.dumps(p))
        try:future.result()
        except ValueError as exc:assert 'BODY revision hash mismatch' in str(exc)
        else:raise AssertionError('stale revision accepted')
        p['body_revision']=tensor_hash(body);p['time']=torch.ones(len(X))
        future=pool.pools[0].submit(resident_job,pickle.dumps(p))
        try:future.result()
        except ValueError as exc:assert 'no-label' in str(exc)
        else:raise AssertionError('labels accepted')
        original_sha=pool.descriptors[0]['descriptor_sha256']
        pool.descriptors[0]['descriptor_sha256']='0'*64
        try:pool.components(trial,X)
        except ValueError as exc:assert 'resident member descriptor changed' in str(exc)
        else:raise AssertionError('public component failure swallowed')
        finally:pool.descriptors[0]['descriptor_sha256']=original_sha
        assert all(f.done() or f.cancelled() or f.running() for f in pool.active)
        # A deferred public call returns no partial geometry and cancels queued
        # jobs. Own running jobs may finish; no foreign process is terminated.
        import parallel_geometry as pg
        original_free=pg.free_memory;pg.free_memory=lambda:pg.RESERVE
        try:pool.components(trial,X)
        except RuntimeError as exc:assert 'RAM admission changed' in str(exc)
        else:raise AssertionError('resource-deferred call returned geometry')
        finally:pg.free_memory=original_free
        assert set(pool.worker_threads)=={1}
        result.update(workers=pool.workers,worker_threads=[1],bitwise_components=True,bitwise_all_BODY_VJP=True,bitwise_full_implicit_and_stopped=True,identical_certificates=True,resident_reconstruction_once=True,warm_revision_cache_unchanged=True,changed_BODY_revision_parity=True,stale_BODY_hash_rejected=True,no_label_payload_rejected=True,child_exception_propagation=True,public_failure_no_partial_geometry=True,resource_defer_no_partial_geometry=True,initial_resident_status=initial,final_resident_status=pool.status(),serial_geometry_seconds=serial_seconds,cold_parallel_geometry_seconds=cold,warm_parallel_geometry_seconds=warm,synthetic_speedup_claim=False)
    try:bound_source(str(HERE/'dynamic_fixture.py'))
    except ValueError:result['arbitrary_source_path_rejected']=True
    else:raise AssertionError('arbitrary source path accepted')
    result['status']='PASS';(HERE/'source_factory_result.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
