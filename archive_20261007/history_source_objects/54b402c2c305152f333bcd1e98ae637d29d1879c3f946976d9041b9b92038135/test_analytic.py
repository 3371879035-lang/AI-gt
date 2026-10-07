"""SOURCE+synthetic only; one preimport >=5.9GiB gate; no actual data/weights."""
import ctypes, hashlib, json, os, pathlib, sys, time, types
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent
CPU=HERE.parent;SNAP=CPU.parent/'actual_snapshot/6d3bb8d1fc6824af065704c29dbf24e185f154ea7a78e70cfc510683515d24ce'
def free():
    class M(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','pt','pa','vt','va','ex')]
    m=M();m.length=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):raise OSError('RAM query')
    return m.available
def save(result):
    (HERE/'synthetic_result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
if __name__=='__main__':
    preimport=free()
    if preimport<5.9*1024**3:save(dict(status='DEFER_PREIMPORT_RAM',available_bytes=preimport));sys.exit(0)
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
sys.path.insert(0,str(CPU));sys.path.insert(0,str(SNAP))
import torch
import numpy as np
from source_factory_parallel import bound_source,tensor_hash
from differentiable_world_view import DifferentiableWorldView
from implicit_transfer import streamed_head_adjoint_vjp
from analytic_geometry import AnalyticGeometry,frozen_input_class
from thread_geometry import ThreadGeometry

class Transform(frozen_input_class(SNAP/'differentiable_world_view.py')):
    def __init__(self,dtype):
        self.columns=[0,1,2];self.center=torch.tensor([.1,-.2,.3],dtype=torch.float64);self.scale=torch.tensor([1.1,.9,1.2],dtype=torch.float64);self.dtype=dtype
def fixed(x):return torch.full((len(x),3),10.,dtype=torch.float64)
def compare(a,b):
    a=a.detach();b=b.detach()
    maxabs=float((a-b).abs().max());maxrel=float(((a-b).abs()/(torch.maximum(a.abs(),b.abs())+1e-30)).max())
    return dict(bitwise=bool(torch.equal(a,b)),max_abs=maxabs,max_relative=maxrel,finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()))
def gradient_compare(a,b):
    by_dtype={}
    for dtype in (torch.float32,torch.float64):
        keys=[n for n,t in a.items() if t.dtype==dtype]
        by_dtype[str(dtype)]=dict(max_abs=max(float((a[n]-b[n]).abs().max()) for n in keys),max_tensor_scaled_linf=max(float((a[n]-b[n]).abs().max())/max(1.,float(a[n].abs().max())) for n in keys),tensor_scaled_tolerance=16*torch.finfo(dtype).eps)
    difference=torch.sqrt(sum((a[n].to(torch.float64)-b[n].to(torch.float64)).square().sum() for n in a))
    norm=torch.sqrt(sum(t.to(torch.float64).square().sum() for t in a.values()))
    return dict(bitwise=all(torch.equal(a[n],b[n]) for n in a),max_abs=max(float((a[n]-b[n]).abs().max()) for n in a),golden_max_abs=max(float(t.abs().max()) for t in a.values()),relative_l2=float(difference/norm.clamp_min(1e-30)),by_dtype=by_dtype)
def gradient_close(a,b):
    return all(float((a[n]-b[n]).abs().max())<=16*torch.finfo(a[n].dtype).eps*max(1.,float(a[n].abs().max())) for n in a)

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    modules={};source_hashes={}
    for sid in ('canonical_distribution','pool_distribution'):
        raw,digest=bound_source(sid);mod=types.ModuleType('_synthetic_known_'+sid);exec(compile(raw,'<synthetic-known-source>','exec'),mod.__dict__);modules[sid]=mod;source_hashes[sid]=digest
    features=['left','right','third'];variants=[('mlp','product','median_mae'),('mlp','product','auxiliary_quantiles'),('additive','product','median_mae'),('additive','bivariate','auxiliary_quantiles'),('additive','pair_attention','median_mae'),('additive','product_augmented','auxiliary_quantiles')]
    experts=[];recipes=[];ids=[];transforms=[]
    for b in range(3):
        experts.append([]);recipes.append([]);ids.append([]);transforms.append([])
        for o in range(19):
            backbone,kind,mode=variants[(b*19+o)%len(variants)];sid=('canonical_distribution','pool_distribution')[(b+o)%2]
            recipe=dict(input_features=features,width=3,depth=2,backbone=backbone,interaction_kind=kind,mode=mode,target_scope='time',pair_names=[['left','right'],['right','third']] if backbone=='additive' else None)
            recipe=modules[sid].validate_recipe(recipe);dtype=torch.float32 if ((b*19+o)//6)%2 else torch.float64
            model=modules[sid]._model(3,np.ones((2,2)),[1],recipe,100+b*19+o).to(dtype=dtype).eval()
            with torch.no_grad():
                for n,t in model.named_parameters():
                    if n.startswith('median_head.') or 'coordinate_weight' in n or 'pair_scores' in n:t.copy_(torch.randn_like(t)*.08)
                model.log_center.fill_(1.)
            experts[b].append(model);recipes[b].append(recipe);ids[b].append(sid);transforms[b].append(Transform(dtype))
    view=DifferentiableWorldView(experts,torch.full((3,19),.001,dtype=torch.float64),fixed,transforms)
    theta=view.clone_initial_theta();torch.manual_seed(99);X=torch.randn(6,3,dtype=torch.float64)
    original_theta=tensor_hash(theta);original_state=[tensor_hash({**dict(m.named_parameters()),**dict(m.named_buffers())}) for world in experts for m in world]
    rng=torch.random.get_rng_state().clone();analytic=AnalyticGeometry(view,recipes,ids,str(SNAP/'differentiable_world_view.py'));assert torch.equal(rng,torch.random.get_rng_state())
    result=dict(status='RUNNING',scope='SOURCE_AND_SYNTHETIC_ONLY',actual_teacher_loaded=False,actual_data_loaded=False,actual_labels_loaded=False,preimport_available_bytes=preimport,source_hashes=source_hashes,golden_view_sha256=hashlib.sha256((SNAP/'differentiable_world_view.py').read_bytes()).hexdigest(),factory_architectures_with_synthetic_states=True,variants=[list(v) for v in variants])
    start=time.perf_counter();ga,gr=view.components(theta,X);golden_seconds=time.perf_counter()-start
    start=time.perf_counter();aa,ar=analytic.components(theta,X);analytic_seconds=time.perf_counter()-start
    result['serial_anchor_parity']=compare(ga,aa);result['serial_raw96_parity']=compare(gr,ar)
    assert torch.equal(ga,aa)
    assert torch.allclose(gr,ar,rtol=2e-6,atol=2e-9)
    # All32 directions per original dtype and every source/schema variant.
    member_results=[]
    for b in range(3):
        for o in range(19):
            gv,gd=view.member_geometry(theta,X,b,o);av,ad=analytic.member_geometry(theta,X,b,o)
            c=compare(gd,ad);c.update(branch=b,ordinal=o,dtype=str(next(experts[b][o].parameters()).dtype));member_results.append(c)
            assert torch.equal(gv,av) and torch.allclose(gd,ad,rtol=2e-6,atol=2e-7)
    result['member_direction_parity']=member_results
    view.fix_normalization(theta,X,10.)
    wa=torch.randn(6,dtype=torch.float64);wd=torch.randn(6,96,dtype=torch.float64)
    gg=view.geometry_vjp(theta,X,wa,wd);ag=analytic.geometry_vjp(theta,X,wa,wd)
    result['serial_BODY_VJP_parity']=gradient_compare(gg,ag)
    result['serial_BODY_VJP_worst_keys']=[dict(key=n,max_abs=float((gg[n]-ag[n]).abs().max()),golden_max_abs=float(gg[n].abs().max()),analytic_max_abs=float(ag[n].abs().max())) for n in sorted(theta,key=lambda n:float((gg[n]-ag[n]).abs().max()),reverse=True)[:12]]
    save(result)
    assert gradient_close(gg,ag)
    split=dict(view=lambda t,z:view.physical_anchor_and_head_design(t,z,view.normalization),scale=10.,halves=[dict(X=X[:3],time=torch.tensor([10.3,10.1,10.2],dtype=torch.float64)),dict(X=X[3:],time=torch.tensor([10.2,10.4,10.3],dtype=torch.float64))])
    golden=streamed_head_adjoint_vjp(theta,split,geometry_vjp=view.geometry_vjp,chunk=3)
    analytic_split={**split,'view':analytic.view_geometry}
    serial=streamed_head_adjoint_vjp(theta,analytic_split,geometry_vjp=analytic.geometry_vjp,chunk=3)
    for key in ('gradient','stopped_gradient'):
        result['serial_'+key+'_parity']=gradient_compare(golden[key],serial[key]);assert gradient_close(golden[key],serial[key])
    assert golden['certificates']==serial['certificates'] and golden['smooth_transfer']==serial['smooth_transfer']
    import torch._functorch.eager_transforms as transforms_module
    import torch.autograd.forward_ad as forward_module
    nesting=(transforms_module.JVP_NESTING,forward_module._current_level)
    with ThreadGeometry(analytic,workers=4) as threads:
        started=time.perf_counter()
        for repeat in range(50):
            ta,tr=threads.components(theta,X[:2]);sa,sr=analytic.components(theta,X[:2])
            assert torch.equal(ta,sa) and torch.equal(tr,sr)
            assert (transforms_module.JVP_NESTING,forward_module._current_level)==nesting
        result['fifty_thread_repeats_seconds']=time.perf_counter()-started
        tg=threads.geometry_vjp(theta,X,wa,wd);assert all(torch.equal(ag[n],tg[n]) for n in theta)
        threaded=streamed_head_adjoint_vjp(theta,{**split,'view':threads.view_geometry},geometry_vjp=threads.geometry_vjp,chunk=3)
        for key in ('gradient','stopped_gradient'):assert all(torch.equal(serial[key][n],threaded[key][n]) for n in theta)
        assert serial['certificates']==threaded['certificates']
        result.update(thread_50_repeats_bitwise=True,thread_BODY_VJP_bitwise=True,thread_full_and_stopped_bitwise=True,thread_certificates_identical=True,forward_AD_globals_unchanged=True,thread_resources=threads.status())
        # A forced member exception must restore swapped module state and drain
        # own already-running jobs before allowing a subsequent round.
        original=experts[0][0].backbone.forward
        def failing(*args,**kwargs):raise ValueError('synthetic failure INSIDE swapped backbone forward')
        experts[0][0].backbone.forward=failing
        try:threads.components(theta,X[:2])
        except ValueError as exc:assert 'INSIDE swapped backbone' in str(exc)
        else:raise AssertionError('member failure swallowed')
        finally:experts[0][0].backbone.forward=original
        ta,tr=threads.components(theta,X[:2]);sa,sr=analytic.components(theta,X[:2]);assert torch.equal(ta,sa) and torch.equal(tr,sr)
        result['member_error_restoration_and_recovery']=threads.status()['all_member_states_restored']
        import threading
        entered=threading.Event();release=threading.Event()
        def occupy_round():
            with analytic.round_lock:entered.set();release.wait(5)
        competitor=threading.Thread(target=occupy_round);competitor.start();assert entered.wait(5)
        try:threads.components(theta,X[:2])
        except RuntimeError as exc:assert 'exclusive geometry round' in str(exc)
        else:raise AssertionError('overlapping round accepted')
        finally:release.set();competitor.join(5)
        result['concurrent_round_rejected']=True
        import parallel_geometry as resource_module
        old_free=resource_module.free_memory;resource_module.free_memory=lambda:resource_module.RESERVE
        try:threads.components(theta,X[:2])
        except RuntimeError as exc:assert 'buffer admission' in str(exc)
        else:raise AssertionError('resource-deferred analytical round returned output')
        finally:resource_module.free_memory=old_free
        result['resource_defer_no_partial_geometry']=True
    scaling=[]
    for workers in (8,None):
        with ThreadGeometry(analytic,workers=workers) as scaled:
            ta,tr=scaled.components(theta,X[:2]);sa,sr=analytic.components(theta,X[:2]);assert torch.equal(ta,sa) and torch.equal(tr,sr)
            scaling.append(scaled.status())
    result['dynamic_thread_scaling']=scaling
    finite_difference=[]
    for variant in range(6):
        b,o=next((b,o) for b in range(3) for o in range(19) if (b*19+o)%6==variant and next(experts[b][o].parameters()).dtype==torch.float64)
        gradient=analytic.member_vjp(theta,X,b,o,wa,wd)
        direction={n:torch.randn_like(t) for n,t in gradient.items()}
        length=torch.sqrt(sum(t.square().sum() for t in direction.values()))
        direction={n:t/length for n,t in direction.items()}
        def value_at(offset):
            local={**theta,**{n:(theta[n]+offset*direction[n]) for n in direction}}
            with torch.no_grad():value,raw=analytic.member_geometry(local,X,b,o)
            norm=view.normalization;c=view.coefficients[b,o].to(torch.float64)
            return float((wa*c*value/3).sum()+(wd.reshape(len(X),3,32)[:,b]*norm['mean_time']*c*raw/norm['rms'][b]/3).sum())
        numerical=(value_at(1e-5)-value_at(-1e-5))/(2e-5)
        adjoint=float(sum((gradient[n]*direction[n]).sum() for n in gradient))
        error=abs(numerical-adjoint)
        assert error<=1e-7*max(1.,abs(adjoint))
        finite_difference.append(dict(variant=variant,numerical=numerical,analytic=adjoint,absolute_error=error))
    result['all_variant_float64_directional_finite_difference']=finite_difference
    # Explicit clamp boundaries and both sides, HEAD bias + original center.
    boundaries=[]
    for dtype in (torch.float32,torch.float64):
        b,o=next((b,o) for b in range(3) for o in range(19) if next(experts[b][o].parameters()).dtype==dtype)
        backup={n:t.clone() for n,t in view.frozen[b][o].items() if n.startswith('median_head.')};center=view.buffers[b][o]['log_center'].clone()
        try:
            view.frozen[b][o]['median_head.weight'].zero_();view.buffers[b][o]['log_center'].zero_()
            for value in (-25.001,-25.,-24.999,24.999,25.,25.001):
                view.frozen[b][o]['median_head.bias'].fill_(value)
                gv,gd=view.member_geometry(theta,X[:2],b,o);av,ad=analytic.member_geometry(theta,X[:2],b,o)
                parity=compare(gd,ad);parity.update(dtype=str(dtype),log_value=value)
                assert torch.equal(gv,av) and torch.allclose(gd,ad,rtol=2e-6,atol=1e-20)
                if abs(value)>25:assert not torch.any(ad)
                elif abs(value)==25:assert torch.any(ad)
                boundaries.append(parity)
        finally:
            for n,t in backup.items():view.frozen[b][o][n].copy_(t)
            view.buffers[b][o]['log_center'].copy_(center)
    result['clamp_boundaries']=boundaries
    assert tensor_hash(theta)==original_theta
    assert [tensor_hash({**dict(m.named_parameters()),**dict(m.named_buffers())}) for world in experts for m in world]==original_state
    badids=[world[:] for world in ids];badids[0][0]='unreviewed_source'
    try:AnalyticGeometry(view,recipes,badids,str(SNAP/'differentiable_world_view.py'))
    except TypeError as exc:assert 'unknown architecture source' in str(exc)
    else:raise AssertionError('unsupported source fallback')
    original_activation=experts[0][0].backbone[1];experts[0][0].backbone[1]=torch.nn.ReLU()
    try:AnalyticGeometry(view,recipes,ids,str(SNAP/'differentiable_world_view.py'))
    except TypeError as exc:assert 'module type' in str(exc)
    else:raise AssertionError('unknown nonlinearity silently accepted')
    finally:experts[0][0].backbone[1]=original_activation
    result['unknown_activation_rejected']=True
    result.update(status='PASS_SOURCE_SYNTHETIC_GOLDEN_VJP_ROUNDING_REQUIRES_ROOT_REVIEW',original_theta_unchanged=True,all_model_states_unchanged=True,unknown_source_rejected=True,rng_restored_after_factory_validation=True,golden_serial_geometry_seconds=golden_seconds,analytic_serial_geometry_seconds=analytic_seconds,actual_speedup_claim=False,numeric_tolerance_is_source_gate_evidence_not_official_acceptance=True)
    save(result);print(json.dumps({k:v for k,v in result.items() if k not in ('member_direction_parity','clamp_boundaries')},indent=2))
if __name__=='__main__':
    try:main()
    except Exception as exc:
        import traceback
        prior=json.loads((HERE/'synthetic_result.json').read_text()) if (HERE/'synthetic_result.json').exists() else {}
        prior.update(status='FAIL_SOURCE_SYNTHETIC_ENGINEERING',error=str(exc),traceback=traceback.format_exc(),actual_teacher_loaded=False,actual_data_loaded=False);save(prior);raise
