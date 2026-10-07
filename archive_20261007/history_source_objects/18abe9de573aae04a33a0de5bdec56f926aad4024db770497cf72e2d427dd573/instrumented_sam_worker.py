"""Observe original FIT guards without replacing their math or retrying them.

This source is outside the immutable capsule. Training requires a separately
reviewed approval and reuses the original fixed worker/capsule/freeze unchanged.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

CAPSULE_SHA='a070d339f589acaceb82e911332b570b8cf9c46b5e5e74fb28f096ab08363a36'
FREEZE_SHA='c75447cb960fb4c7954c4706a2543ebc47148aa4b8ec79ed11b2469bcc095b11'
RHO0_RESULT_SHA='371791646842dacbaab2eb6589236c8c798cc07210d50c48ae4deeb8b658fc6f'
ORIGINAL_SAM_LOG_SHA='d4b74bc2b2636960f6c61ee2b2af18029946576018af5eccf20262e8bd492cce'
RECOVERY_OUTPUT='/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1/sam_recovery_monitored_v1/research_sam'


def install_observer(base,np,torch,common,trace):
    original_validate=base.validate_packet
    calls=[]
    def snapshot(p):
        return base.tensor_hash({k:v for k,v in p.items() if torch.is_tensor(v)})
    def rng():
        return base.tree_hash(dict(torch_cpu=torch.get_rng_state(),numpy_global=np.random.get_state()))
    def observed_validate(p):
        # Compute no log before the original first log; retain its actual bytes.
        before=snapshot(p);rng_before=rng();logs=[]
        original_log=torch.Tensor.log
        target=p.get('fit_y_physical')
        def log_observer(t,*a,**k):
            result=original_log(t,*a,**k)
            if t is target:
                logs.append(dict(raw=result.detach().cpu().contiguous().numpy().tobytes(),
                                 shape=tuple(result.shape),dtype=str(result.dtype)))
            return result
        error=None;passed=False
        torch.Tensor.log=log_observer
        try:
            original_validate(p)
            passed=True
        except BaseException as exc:
            error=exc
        finally:
            torch.Tensor.log=original_log
        after=snapshot(p);rng_after=rng()
        record=dict(call=len(calls)+1,original_guard_passed=passed,
            original_exception=None if error is None else repr(error),
            original_validate_module=original_validate.__module__,
            original_validate_source_file=original_validate.__code__.co_filename,
            original_validate_source_sha256=common.sha(original_validate.__code__.co_filename),
            packet_tensor_content_sha256_before=before,packet_tensor_content_sha256_after=after,
            CPU_tensor_content_unchanged=before==after,CPU_and_numpy_RNG_unchanged=rng_before==rng_after,
            CPU_numpy_RNG_sha256_before=rng_before,CPU_numpy_RNG_sha256_after=rng_after,
            original_log_calls_captured=len(logs),Tensor_log_method_restored=torch.Tensor.log is original_log,
            actual_log_sha256=[hashlib.sha256(v['raw']).hexdigest() for v in logs],
            configuration=dict(torch_version=torch.__version__,numpy_version=np.__version__,
                CPU_capability=torch.backends.cpu.get_cpu_capability(),threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
                CUDA_configured=torch.cuda.is_initialized(),CUDA_runtime=torch.version.cuda,
                default_dtype=str(torch.get_default_dtype()),default_device=str(torch.get_default_device())),
            environment={n:os.environ.get(n) for n in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','CUBLAS_WORKSPACE_CONFIG','ATEN_CPU_CAPABILITY','LD_PRELOAD']},
            query_truth_read=False,optimizer_updates_by_observer=0,backward_calls_by_observer=0,
            original_guard_not_bypassed=True,guard_tolerance_not_changed=True)
        scalar_ok=None
        def finite_float(value):
            value=float(value)
            return value if math.isfinite(value) else None
        if len(logs)==2:
            shape=logs[0]['shape']
            first=np.frombuffer(logs[0]['raw'],dtype=np.float64).reshape(shape)
            second=np.frombuffer(logs[1]['raw'],dtype=np.float64).reshape(shape)
            mean=p['target_mean'].numpy();std=p['target_std'].numpy();z=p['fit_y_z'].numpy()
            rebuilt=(first-mean)/std
            allowance=64*np.finfo(np.float64).eps*(1+np.abs(mean)+np.abs(second))/std
            delta=np.abs(rebuilt-z)
            scalar=np.asarray([[math.log(float(v)) for v in row] for row in target.numpy()],dtype=np.float64)
            scalar_allowance=64*np.finfo(np.float64).eps*(1+np.abs(mean)+np.abs(scalar))/std
            scalar_delta=np.abs((scalar-mean)/std-z)
            scalar_ok=bool(np.all(scalar_delta<=scalar_allowance))
            record.update(captured_guard_finite=bool(np.isfinite(delta).all() and np.isfinite(allowance).all()),
                captured_log_nonfinite_count=int(np.sum(~np.isfinite(first))+np.sum(~np.isfinite(second))),
                captured_delta_nonfinite_count=int(np.sum(~np.isfinite(delta))),
                captured_allowance_nonfinite_count=int(np.sum(~np.isfinite(allowance))),
                captured_guard_failure_count=int(np.sum(delta>allowance)),
                captured_guard_maximum_delta=finite_float(np.max(delta)),
                captured_guard_maximum_delta_to_allowance=finite_float(np.max(delta/allowance)),
                captured_first_second_log_maximum_difference=finite_float(np.max(np.abs(first-second))),
                scalar_libm_same_64eps_guard_passed=scalar_ok,
                scalar_libm_maximum_delta_to_allowance=finite_float(np.max(scalar_delta/scalar_allowance)),
                scalar_libm_vs_actual_first_log_maximum_difference=finite_float(np.max(np.abs(scalar-first))))
        calls.append(record)
        common.write(trace,dict(schema='original_FIT_guard_observer_v1',own_identity=common.own_identity(),
            observer_source_sha256=common.sha(__file__),calls=calls,
            no_guard_bypass=True,no_tolerance_change=True,no_tensor_recalibration=True,
            no_optimizer_or_backward_by_observer=True))
        if error is not None:raise error
        if not passed or before!=after or rng_before!=rng_after or len(logs)!=2 or scalar_ok is not True:
            raise RuntimeError('Original guard observer identity/scalar/RNG isolation check failed closed')
    base.validate_packet=observed_validate
    return original_validate,observed_validate,calls


def approve_research(args,common,manifest,cap):
    if not args.approval or not args.freeze:raise ValueError('Root-reviewed independent recovery approval is required')
    _,freeze,freeze_sha=common.validate_freeze(args.capsule,args.freeze)
    if cap!=CAPSULE_SHA or freeze_sha!=FREEZE_SHA:raise ValueError('Original immutable pair binding changed')
    approval=common.read(args.approval)
    required=dict(schema='authorized_monitored_zero_update_SAM_recovery_v1',authorized=True,
        original_capsule_manifest_sha256=CAPSULE_SHA,original_freeze_sha256=FREEZE_SHA,
        observer_source_sha256=common.sha(__file__),method='sam_rho005',seed=263003,
        target_steps=1000,remaining_updates=1000,checkpoint_points=[0,500,1000],
        fresh_only=True,rho0_rerun=False,automatic_retry=False,query_truth_absent=True,
        output=RECOVERY_OUTPUT,original_cause_unknown=True,guard_tolerance_unchanged=True)
    if any(approval.get(k)!=v for k,v in required.items()):raise ValueError('Fixed residual-budget recovery approval differs')
    root=Path(args.capsule).parent
    if common.sha(root/'research_run_v1/rho0_doublepass/RESULT.json')!=RHO0_RESULT_SHA \
            or common.sha(root/'research_run_v1/sam_rho005_stdout.log')!=ORIGINAL_SAM_LOG_SHA:
        raise ValueError('Completed rho0 / original zero-update SAM evidence differs')
    review=approval['root_review']
    if not Path(review['path']).is_absolute() or common.sha(review['path'])!=review['sha256']:
        raise ValueError('Concrete independent root recovery review is not hash bound')
    actual=common.read(review['path'])
    if actual.get('recovery_authorized') is not True or actual.get('remaining_updates')!=1000 \
            or actual.get('rho0_rerun') is not False or actual.get('observer_source_sha256')!=common.sha(__file__):
        raise ValueError('Root source/remaining-budget review does not authorize this exact observer')
    return approval


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=['preflight','research','audit'])
    p.add_argument('--capsule',required=True);p.add_argument('--freeze');p.add_argument('--approval')
    p.add_argument('--output',required=True);p.add_argument('--audit-request')
    p.add_argument('--device',default='cuda:0',choices=['cpu','cuda:0'])
    args=p.parse_args()
    capsule=Path(args.capsule).resolve();sys.path.insert(0,str(capsule))
    import runtime_common as common
    import research_worker as worker
    manifest,cap=common.validate_capsule(capsule)
    if cap!=CAPSULE_SHA:raise ValueError('Only original exact immutable f0 capsule is allowed')
    output=Path(args.output).resolve()
    if output.exists():raise FileExistsError('Each monitored execution/preflight requires a new own output')
    if args.mode!='preflight':
        approve_research(args,common,manifest,cap)
        if args.device!='cuda:0':raise ValueError('Fixed research/audit CUDA protocol required')
        if args.mode=='research' and str(output)!=RECOVERY_OUTPUT:raise ValueError('Unique SAM-only output is fixed')
    identity_path=output.with_name(output.name+'_OBSERVER_PID.json')
    trace=output.with_name(output.name+'_GUARD_TRACE.json')
    if identity_path.exists() or trace.exists():raise FileExistsError('Do not overwrite observer receipts')
    common.write(identity_path,dict(own_identity=common.own_identity(),mode=args.mode,
        observer_source_sha256=common.sha(__file__),capsule_manifest_sha256=cap,
        original_freeze_sha256=FREEZE_SHA,method='sam_rho005',maximum_research_updates=1000 if args.mode=='research' else 0,
        query_truth_read=False,original_cause_unknown=True,no_retry=True))
    original_load=worker.load_runtime;installed={}
    def observed_load(path):
        np,torch,base,FreshSAM=original_load(path)
        original,observed,calls=install_observer(base,np,torch,common,trace)
        installed.update(base=base,original=original,observed=observed,calls=calls,np=np,torch=torch)
        return np,torch,base,FreshSAM
    worker.load_runtime=observed_load
    try:
        if args.mode=='research':
            original_args=argparse.Namespace(capsule=str(capsule),freeze=args.freeze,output=str(output),
                method='sam_rho005',device='cuda:0',threads=2,resume_state=None,resume_sha=None,audit_request=None)
            worker.run(original_args)
        elif args.mode=='audit':
            if not args.audit_request:raise ValueError('Fresh zero-update saved audit request required')
            request=common.read(args.audit_request)
            if Path(request['output']).resolve()!=output or request.get('method')!='sam_rho005' \
                    or request.get('research_saved_inference') is not True:
                raise ValueError('Only exact own SAM research saved audit output is permitted')
            worker.audit(argparse.Namespace(capsule=str(capsule),audit_request=args.audit_request))
        else:
            np,torch,base,FreshSAM=worker.load_runtime(capsule)
            if args.device=='cpu':base.configure(threads=2)
            else:worker.configure(torch,base,2,'cuda:0')
            worker.deny_training_network()
            worker.restrict_input_loads(torch,np,{capsule/manifest['packet']['file']:manifest['packet']['sha256']})
            packet=worker.packet(capsule,manifest,torch,base)
            base.validate_packet(packet)
            common.write(output,dict(schema='SAM_guard_observer_preflight_v1',passed=True,
                capsule_manifest_sha256=cap,observer_source_sha256=common.sha(__file__),original_guard_calls=2,
                original_guard_passed=True,CPU_tensors_unchanged=True,CPU_and_numpy_RNG_unchanged=True,
                scalar_same_guard_passed=True,model_constructed=False,optimizer_updates=0,backward_calls=0,
                query_truth_read=False,device=args.device,trace=str(trace),trace_sha256=common.sha(trace)))
    except BaseException as error:
        common.write(output.with_name(output.name+'_OBSERVER_FAILED.json'),dict(error=repr(error),mode=args.mode,
            original_cause_unknown=True,no_retry=True,observer_source_sha256=common.sha(__file__),
            trace=str(trace),trace_exists=trace.exists(),query_truth_read=False))
        raise
    finally:
        if installed:installed['base'].validate_packet=installed['original']
        worker.load_runtime=original_load

if __name__=='__main__':main()
