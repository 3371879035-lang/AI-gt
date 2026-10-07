"""Portable fixed-f0 research worker. Source preparation is not a launch.

The fixed1000-update run requires a final CUDA engineering gate and independent
freeze. No metric labels/teacher/legacy states are read. Separate audit mode has
a hard two-engineering-update state cap and never takes an optimizer step.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import runtime_common as common

def load_runtime(capsule):
    # Capsule has already been checked before any model module is imported.
    sys.path.insert(0,str(Path(capsule)/'source'))
    import numpy as np
    import torch
    import source_engine as base
    from sam_engine import FreshSAM
    return np,torch,base,FreshSAM

def configure(torch,base,threads,device):
    if threads!=2 or device!='cuda:0':raise ValueError('Fixed CUDA0/two-thread protocol required')
    base.configure(threads=threads)
    if not torch.cuda.is_available():raise RuntimeError('CUDA must be actually available;noCPUfallback')
    torch.cuda.set_device(torch.device(device))

def deny_training_network():
    def denied(*args,**kwargs):raise RuntimeError('Network access is forbidden in this own worker')
    socket.socket.connect=denied;socket.socket.connect_ex=denied;socket.create_connection=denied

def packet(capsule,manifest,torch,base):
    path=Path(capsule)/manifest['packet']['file']
    if common.sha(path)!=manifest['packet']['sha256']:raise ValueError('Packet bytes differ')
    p=torch.load(path,map_location='cpu',weights_only=True)
    p['_input_sha256']=manifest['packet']['sha256'];base.validate_packet(p)
    if p['scope']!=common.PLAN['scope'] or len(p['fit_ids'])!=1468 or len(p['query_ids'])!=368 \
            or p['provenance']['source_FIT_ids_sha256']!=manifest['packet']['FIT_ids_sha256']:
        raise ValueError('Exact current f0 FIT order/labels/features are not bound')
    return p

def restrict_input_loads(torch,np,allowed):
    originals=(torch.load,np.load)
    allowed={Path(path).resolve():digest for path,digest in allowed.items()}
    def bounded_load(path,*args,**kwargs):
        if not isinstance(path,(str,os.PathLike)) or Path(path).resolve() not in allowed \
                or common.sha(path)!=allowed[Path(path).resolve()]:
            raise RuntimeError('Only verified FIT packet/own matching continuation can be loaded')
        return originals[0](path,*args,**kwargs)
    def no_array_load(*args,**kwargs):raise RuntimeError('Prediction/teacher/CSV/data-bank inputs are forbidden')
    torch.load=bounded_load;np.load=no_array_load

def array_hash(np,value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()

def audit(args):
    capsule=Path(args.capsule).resolve();manifest,manifest_sha=common.validate_capsule(capsule)
    request_path=Path(args.audit_request).resolve();request=common.read(request_path)
    engineering=request.get('engineering_audit') is True
    research=request.get('research_saved_inference') is True
    if engineering==research or (engineering and request.get('maximum_steps')!=2) \
            or (research and request.get('maximum_steps') not in (0,500,1000)) \
            or request.get('method') not in common.PLAN['methods'] or request.get('seed')!=263003 \
            or request.get('capsule_manifest_sha256')!=manifest_sha \
            or request.get('source_hashes')!=manifest['source_hashes']:
        raise ValueError('Only this capsule\'s fixed engineering/research saved decoder is permitted')
    research_job=None;freeze_sha=None
    if research:
        _,freeze,freeze_sha=common.validate_freeze(capsule,request['freeze_path'])
        research_job=dict(freeze_sha256=freeze_sha,capsule_manifest_sha256=manifest_sha,
                         method=request['method'],target_steps=1000,scope=common.PLAN['scope'],seed=263003)
    np,torch,base,FreshSAM=load_runtime(capsule)
    output=Path(request['output']).resolve()
    if output.exists():raise FileExistsError('Fresh own decoder output exists')
    common.write(output.with_name(output.stem+'_PID.json'),dict(identity=common.own_identity(),
        source_hashes=manifest['source_hashes'],capsule_manifest_sha256=manifest_sha,
        request_sha256=common.sha(request_path),research_updates=0))
    configure(torch,base,2,'cuda:0');deny_training_network()
    checkpoint=Path(request['checkpoint']).resolve()
    restrict_input_loads(torch,np,{capsule/manifest['packet']['file']:manifest['packet']['sha256'],
                                  checkpoint:request['checkpoint_sha256']})
    p=packet(capsule,manifest,torch,base)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if state['steps']!=request['maximum_steps'] or base.tree_hash(state)!=request['complete_state_sha256'] \
            or (research and state.get('research_job')!=research_job) \
            or (engineering and 'research_job' in state):
        raise ValueError('Saved authorized state step/hash/job differs')
    net=FreshSAM(p,request['method'],seed=263003,device='cuda:0',resume=state,source_hashes=manifest['source_hashes'])
    before_state=net.state()
    if research:before_state['research_job']=research_job
    before=base.tree_hash(before_state);prediction=net.predict();after_state=net.state()
    if research:after_state['research_job']=research_job
    after=base.tree_hash(after_state)
    if before!=after or before!=request['complete_state_sha256'] \
            or array_hash(np,prediction)!=request['prediction_array_sha256']:
        raise ValueError('Fresh complete-state/inference replay differs')
    FIT_replay_sha=None
    if research:
        old_fit_path=Path(request['FIT_evaluation_path']).resolve()
        if common.sha(old_fit_path)!=request['FIT_evaluation_sha256']:
            raise ValueError('Recorded research FIT evaluation hash differs')
        fit=net.evaluate_fit()
        fit_replay_path=output.with_name(output.stem+'_FIT_EVAL.json')
        common.write(fit_replay_path,fit)
        FIT_replay_sha=common.sha(fit_replay_path)
        if FIT_replay_sha!=request['FIT_evaluation_sha256']:
            raise ValueError('Fresh research FIT evaluation replay differs')
        checked=net.state();checked['research_job']=research_job
        if base.tree_hash(checked)!=before:raise ValueError('FIT replay changed complete research state')
    common.write(output,dict(passed=True,schema='cold_sam_fresh_CUDA_saved_decoder_v1',
        complete_state_sha256=before,prediction_array_sha256=array_hash(np,prediction),
        optimizer_updates=0,query_truth_read=False,source_hashes=manifest['source_hashes'],
        capsule_manifest_sha256=manifest_sha,freeze_sha256=freeze_sha,device='cuda:0',
        engineering_audit=engineering,research_saved_inference=research,checkpoint_step=state['steps'],
        FIT_evaluation_replayed_exact=bool(research),FIT_evaluation_sha256=FIT_replay_sha))
    print(json.dumps(dict(passed=True,output=str(output),sha256=common.sha(output))))

def run(args):
    capsule=Path(args.capsule).resolve();freeze_path=Path(args.freeze).resolve();out=Path(args.output).resolve()
    manifest,freeze,freeze_sha=common.validate_freeze(capsule,freeze_path)
    if args.method not in common.PLAN['methods'] or args.device!='cuda:0' or args.threads!=2:
        raise ValueError('Unspecified method/device/threads are prohibited')
    if out.exists():raise FileExistsError('Each fresh process needs a new isolated output directory')
    out.mkdir(parents=True)
    common.write(out/'PID.json',dict(identity=common.own_identity(),source_hashes=manifest['source_hashes'],
        capsule_manifest_sha256=freeze['capsule_manifest_sha256'],freeze_sha256=freeze_sha,
        packet_sha256=manifest['packet']['sha256'],method=args.method,seed=263003,
        target_steps=1000,created_at_utc=datetime.now(timezone.utc).isoformat()))
    np,torch,base,FreshSAM=load_runtime(capsule)
    configure(torch,base,args.threads,args.device);deny_training_network()
    allowed={capsule/manifest['packet']['file']:manifest['packet']['sha256']}
    if (args.resume_state is None)!=(args.resume_sha is None):raise ValueError('Own resume path and concretehash are inseparable')
    if args.resume_state:allowed[Path(args.resume_state).resolve()]=args.resume_sha
    restrict_input_loads(torch,np,allowed)
    p=packet(capsule,manifest,torch,base)
    job=dict(freeze_sha256=freeze_sha,capsule_manifest_sha256=freeze['capsule_manifest_sha256'],
             method=args.method,target_steps=1000,scope=common.PLAN['scope'],seed=263003)
    resume=None
    if args.resume_state:
        resume=torch.load(Path(args.resume_state).resolve(),map_location='cpu',weights_only=False)
        if resume.get('research_job')!=job or not 0<resume.get('steps',-1)<1000:
            raise ValueError('Only own samefreeze/scope/method research checkpoint may resume;engineering checkpoints forbidden')
    net=FreshSAM(p,args.method,seed=263003,device=args.device,resume=resume,source_hashes=manifest['source_hashes'])
    cuda_gate=common.read(freeze['final_cuda_gate']['path'])
    if net.initial_parameter_sha256!=cuda_gate['initial_parameter_sha256']:
        raise ValueError('Fresh cold initialization differs from actual CUDA contract')
    initial=net.steps;records=[];counts=dict(AdamW_steps_this_process=0,backward_calls_this_process=0)
    original_step,original_backward=torch.optim.AdamW.step,torch.autograd.backward
    def step(*a,**k):
        value=original_step(*a,**k);counts['AdamW_steps_this_process']+=1;return value
    def backward(*a,**k):
        value=original_backward(*a,**k);counts['backward_calls_this_process']+=1;return value
    torch.optim.AdamW.step,torch.autograd.backward=step,backward
    started=time.monotonic();update_seconds=0.
    def checkpoint():
        state=net.state();state['research_job']=job
        path=out/f'STATE_step{net.steps:06d}.pt';temporary=path.with_suffix('.partial')
        torch.save(state,temporary);os.replace(temporary,path)
        prediction=net.predict();pred_path=out/f'prediction{net.steps:06d}.npz'
        np.savez_compressed(pred_path,ids=np.asarray(p['query_ids']),prediction=prediction)
        fit=net.evaluate_fit()
        fit_path=out/f'FIT_EVAL_{net.steps:06d}.json';common.write(fit_path,fit)
        rec=dict(step=net.steps,checkpoint=str(path),checkpoint_sha256=common.sha(path),
                 complete_state_sha256=base.tree_hash(state),model_sha256=state['model_sha256'],
                 optimizer_sha256=base.tree_hash(state['optimizer']),prediction=str(pred_path),
                 prediction_sha256=common.sha(pred_path),prediction_array_sha256=array_hash(np,prediction),
                 query_IDs_sha256=hashlib.sha256('\n'.join(p['query_ids']).encode()).hexdigest(),
                 FIT_evaluation=str(fit_path),FIT_evaluation_sha256=common.sha(fit_path),query_truth_physically_absent=True)
        records.append(rec);common.write(out/'CHECKPOINTS.json',records)
    try:
        checkpoint()
        while net.steps<1000:
            start=time.monotonic();net.update();update_seconds+=time.monotonic()-start
            if net.steps in (500,1000):checkpoint()
        if counts['AdamW_steps_this_process']!=1000-initial or counts['backward_calls_this_process']!=2*(1000-initial):
            raise RuntimeError('Actual optimizer/backward counts differ from fixed cumulative budget')
        common.validate_freeze(capsule,freeze_path)
        last=records[-1]
        result=dict(schema='cold_sam_fixed_f0_research_result_v1',status='complete',scope=common.PLAN['scope'],
            method=args.method,seed=263003,initial_steps=initial,completed_steps=1000,
            segment_updates=1000-initial,cumulative_gradient_passes=2000,
            **counts,config=base.CONFIG,source_hashes=manifest['source_hashes'],
            initial_parameter_sha256=net.initial_parameter_sha256,packet_sha256=manifest['packet']['sha256'],
            freeze_sha256=freeze_sha,capsule_manifest_sha256=freeze['capsule_manifest_sha256'],
            checkpoint=last['checkpoint'],checkpoint_sha256=last['checkpoint_sha256'],
            complete_state_sha256=last['complete_state_sha256'],optimizer_sha256=last['optimizer_sha256'],
            prediction=last['prediction'],prediction_sha256=last['prediction_sha256'],
            prediction_array_sha256=last['prediction_array_sha256'],fixed_checkpoint_points=[0,500,1000],
            checkpoint_records=records,query_truth_physically_absent=True,query_truth_accessed=False,
            query_metric_calculated=False,teacher_or_legacy_state_used=False,network_disabled_for_training=True,
            torch_num_threads=torch.get_num_threads(),device=args.device,torch_version=torch.__version__,
            CUDA_runtime=torch.version.cuda,training_update_seconds=update_seconds,
            elapsed_seconds=time.monotonic()-started,actual_optimizer_RNG_continuation=bool(resume),
            no_full_Dream_RSI_claim=True,independent_saved_research_decoder_audit_pending=True)
        common.write(out/'RESULT.json',result)
        print(json.dumps(dict(status='complete',method=args.method,completed_steps=1000,result=str(out/'RESULT.json'))))
    except BaseException as error:
        common.write(out/'FAILED.json',dict(status='failed',error=repr(error),method=args.method,
            last_completed_steps=net.steps,actual_counts=counts,source_hashes=manifest['source_hashes'],
            packet_sha256=manifest['packet']['sha256'],freeze_sha256=freeze_sha,query_truth_accessed=False))
        raise
    finally:
        torch.optim.AdamW.step,torch.autograd.backward=original_step,original_backward

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--capsule',required=True);p.add_argument('--freeze');p.add_argument('--output')
    p.add_argument('--method',choices=['rho0_doublepass','sam_rho005']);p.add_argument('--device',default='cuda:0')
    p.add_argument('--threads',type=int,default=2);p.add_argument('--resume-state');p.add_argument('--resume-sha')
    p.add_argument('--audit-request')
    args=p.parse_args()
    if args.audit_request:
        if any((args.freeze,args.output,args.method,args.resume_state,args.resume_sha)):
            raise ValueError('Engineering decoder audit cannot also run research')
        audit(args)
    else:
        if not all((args.freeze,args.output,args.method)):raise ValueError('Research requiresfinalfreeze/output/method')
        run(args)
if __name__=='__main__':main()
