"""One residual SAM child + three zero-update saved audits; never rerun rho0."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--capsule',required=True);parser.add_argument('--freeze',required=True)
    parser.add_argument('--approval',required=True);parser.add_argument('--observer',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    capsule=Path(args.capsule).resolve();sys.path.insert(0,str(capsule))
    import runtime_common as c
    manifest,cap=c.validate_capsule(capsule)
    out=Path(args.output).resolve();observer=Path(args.observer).resolve()
    if out.exists():raise FileExistsError('Unique recovery controller output already exists; no retries')
    approval=c.read(args.approval)
    if approval.get('observer_source_sha256')!=c.sha(observer) \
            or approval.get('recovery_controller_source_sha256')!=c.sha(__file__):
        raise ValueError('Root recovery approval does not bind these exact independent sources')
    spec=importlib.util.spec_from_file_location('fixed_guard_observer',observer)
    obs=importlib.util.module_from_spec(spec);spec.loader.exec_module(obs)
    obs.approve_research(argparse.Namespace(approval=args.approval,freeze=args.freeze,capsule=str(capsule)),c,manifest,cap)
    root=capsule.parent;sam=Path(obs.RECOVERY_OUTPUT)
    if sam.exists():raise FileExistsError('Do not restart/overwrite any recovery research output')
    rho0_result=root/'research_run_v1/rho0_doublepass/RESULT.json'
    rho0=c.read(rho0_result)
    if rho0['completed_steps']!=1000 or rho0['AdamW_steps_this_process']!=1000 \
            or rho0['backward_calls_this_process']!=2000:
        raise ValueError('Original matched rho0 accounting differs')
    old_failure=c.read(root/'research_run_v1/FAILED.json')
    old=rho0_audits=old_failure['completed_verified_children']
    if len(old)!=1 or old[0]['method']!='rho0_doublepass' \
            or [r['step'] for r in old[0]['saved_decoder_audits']]!=[0,500,1000]:
        raise ValueError('Original matched three-audit control ledger is absent')
    for audit in old[0]['saved_decoder_audits']:
        if c.sha(audit['receipt_path'])!=audit['receipt_sha256'] \
                or c.read(audit['receipt_path']).get('passed') is not True:
            raise ValueError('Original rho0 saved audit differs')
    out.mkdir(parents=True)
    c.write(out/'CONTROLLER_STARTED.json',dict(schema='monitored_SAM_recovery_controller_started_v1',
        own_identity=c.own_identity(),capsule_manifest_sha256=cap,original_freeze_sha256=c.sha(args.freeze),
        approval_sha256=c.sha(args.approval),observer_source_sha256=c.sha(observer),
        controller_source_sha256=c.sha(__file__),rho0_result_sha256=c.sha(rho0_result),
        remaining_research_updates=1000,controller_model_updates=0,automatic_retry=False,
        rho0_rerun=False,query_truth_read=False))
    environment=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
    common_command=[sys.executable,'-X','utf8','-B',str(observer),'--capsule',str(capsule),
        '--freeze',args.freeze,'--approval',args.approval,'--device','cuda:0']
    audits=[];sam_verified=False;child_pid=None;stage='before_unique_SAM_child'
    def child(command,prefix):
        nonlocal child_pid
        c.write(out/(prefix+'_CHILD_PLANNED.json'),dict(command=command,approval_sha256=c.sha(args.approval),
            observer_source_sha256=c.sha(observer),no_retry=True))
        with (out/(prefix+'_stdout.log')).open('xb') as log:
            process=subprocess.Popen(command,cwd=str(capsule),env=environment,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            child_pid=process.pid
            c.write(out/(prefix+'_CREATED_CHILD.json'),dict(directly_created_pid=child_pid,command=command))
            code=process.wait()
        if code:raise RuntimeError('Own child exited nonzero: '+str(code))
    try:
        stage='unique_SAM_research'
        child(common_command+['--mode','research','--output',str(sam)],'SAM_RESEARCH')
        result_path=sam/'RESULT.json';result=c.read(result_path)
        expected=dict(status='complete',method='sam_rho005',seed=263003,scope='repeat_f0_inner',
            initial_steps=0,completed_steps=1000,segment_updates=1000,AdamW_steps_this_process=1000,
            backward_calls_this_process=2000,source_hashes=manifest['source_hashes'],
            initial_parameter_sha256=rho0['initial_parameter_sha256'],config=rho0['config'],
            packet_sha256=manifest['packet']['sha256'],freeze_sha256=c.sha(args.freeze),
            capsule_manifest_sha256=cap,query_truth_accessed=False,query_metric_calculated=False)
        if any(result.get(k)!=v for k,v in expected.items()):raise ValueError('Actual SAM research accounting/pair binding differs')
        records=result['checkpoint_records']
        if [r['step'] for r in records]!=[0,500,1000]:raise ValueError('Fixed saved points differ')
        for r in records:
            for name,digest in [('checkpoint','checkpoint_sha256'),('prediction','prediction_sha256'),('FIT_evaluation','FIT_evaluation_sha256')]:
                if not Path(r[name]).resolve().is_relative_to(sam) or c.sha(r[name])!=r[digest]:
                    raise ValueError('Own saved checkpoint/prediction/FIT file binding differs')
        sam_verified=True
        c.write(out/'SAM_RESEARCH_VERIFIED.json',dict(actual_AdamW_updates=1000,actual_backward_calls=2000,
            result_path=str(result_path),result_sha256=c.sha(result_path),initial_parameter_sha256=result['initial_parameter_sha256']))
        for r in records:
            step=r['step'];stage='fresh_saved_decoder_step'+str(step)
            target=out/f'SAM_step{step:06d}_SAVED_DECODER.json'
            request=dict(research_saved_inference=True,maximum_steps=step,method='sam_rho005',seed=263003,
                capsule_manifest_sha256=cap,source_hashes=manifest['source_hashes'],freeze_path=args.freeze,
                checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256'],
                complete_state_sha256=r['complete_state_sha256'],prediction_array_sha256=r['prediction_array_sha256'],
                FIT_evaluation_path=r['FIT_evaluation'],FIT_evaluation_sha256=r['FIT_evaluation_sha256'],output=str(target))
            req=out/f'SAM_step{step:06d}_REQUEST.json';c.write(req,request)
            child(common_command+['--mode','audit','--output',str(target),'--audit-request',str(req)],f'SAM_AUDIT_{step:06d}')
            decoded=c.read(target)
            expected=dict(passed=True,optimizer_updates=0,query_truth_read=False,complete_state_sha256=r['complete_state_sha256'],
                prediction_array_sha256=r['prediction_array_sha256'],FIT_evaluation_sha256=r['FIT_evaluation_sha256'],
                source_hashes=manifest['source_hashes'],capsule_manifest_sha256=cap,freeze_sha256=c.sha(args.freeze))
            if any(decoded.get(k)!=v for k,v in expected.items()):raise ValueError('Fresh original SAM saved-state/FIT/query replay differs')
            audits.append(dict(step=step,path=str(target),sha256=c.sha(target),passed=True,optimizer_updates=0))
        c.write(out/'RESULT.json',dict(schema='monitored_SAM_residual_budget_recovery_result_v1',status='complete',
            SAM_actual_AdamW_updates=1000,SAM_actual_backward_calls=2000,rho0_reused_actual_updates=1000,
            pair_total_actual_research_updates=2000,pair_total_actual_backward_calls=4000,
            SAM_three_fresh_saved_audits=audits,original_rho0_three_saved_audits=old[0]['saved_decoder_audits'],
            pair_total_saved_audits=6,rho0_rerun=False,automatic_retry=False,
            source_capsule_freeze_packet_config_seed_unchanged=True,original_cause_unknown=True,
            no_guard_bypass=True,no_tolerance_change=True,no_query_truth_read=True,
            root_local_metric_sign_gate_pending=True,no_more_research_authorized=True,
            original_freeze_sha256=c.sha(args.freeze),approval_sha256=c.sha(args.approval),
            observer_source_sha256=c.sha(observer),controller_source_sha256=c.sha(__file__),
            SAM_result_path=str(result_path),SAM_result_sha256=c.sha(result_path)))
    except BaseException as error:
        c.write(out/'FAILED.json',dict(status='failed_protocol_not_model_negative',stage=stage,error=repr(error),
            own_identity=c.own_identity(),directly_created_child_pid=child_pid,SAM_actual_updates=1000 if sam_verified else 'unknown',
            verified_SAM_saved_audits=audits,rho0_completed_updates_reused=1000,rho0_rerun=False,
            automatic_retry=False,query_truth_read=False,original_cause_unknown=True,
            approval_sha256=c.sha(args.approval),observer_source_sha256=c.sha(observer),controller_source_sha256=c.sha(__file__)))
        raise

if __name__=='__main__':main()
