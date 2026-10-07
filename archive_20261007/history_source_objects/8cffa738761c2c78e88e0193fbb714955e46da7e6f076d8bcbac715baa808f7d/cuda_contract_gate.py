"""Fixed CUDA engineering contracts; ten optimizer steps, zero research steps.

Never consumes query labels or metric_only; legal current f0 capsule only. The
ordinary two-step/rho0 equivalence, both 2 vs 1+1 continuations and two independent
saved CUDA decoders must pass before a separate research freeze can be created.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import runtime_common as common
import research_worker as worker

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--capsule',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    capsule=Path(args.capsule).resolve();out=Path(args.output).resolve()
    manifest,manifest_sha=common.validate_capsule(capsule)
    if out.exists():raise FileExistsError('Each CUDA engineering gate needs a fresh private output directory')
    out.mkdir(parents=True)
    common.write(out/'PID.json',dict(identity=common.own_identity(),source_hashes=manifest['source_hashes'],
        capsule_manifest_sha256=manifest_sha,packet_sha256=manifest['packet']['sha256'],
        declared_engineering_AdamW_steps=10,declared_engineering_backward_calls=18,
        research_training_updates=0,entry_sha256=common.sha(__file__),
        created_at_utc=datetime.now(timezone.utc).isoformat()))
    np,torch,base,FreshSAM=worker.load_runtime(capsule)
    worker.configure(torch,base,2,'cuda:0');worker.deny_training_network()
    worker.restrict_input_loads(torch,np,{capsule/manifest['packet']['file']:manifest['packet']['sha256']})
    p=worker.packet(capsule,manifest,torch,base)
    counts=dict(actual_AdamW_engineering_steps=0,actual_backward_calls=0)
    old_step,old_backward=torch.optim.AdamW.step,torch.autograd.backward
    def step(*a,**k):
        value=old_step(*a,**k);counts['actual_AdamW_engineering_steps']+=1;return value
    def backward(*a,**k):
        value=old_backward(*a,**k);counts['actual_backward_calls']+=1;return value
    def equal_training(a,b):
        keys=('model','optimizer','rows_rng','torch_cpu_rng','torch_cuda_rng','module_training_modes',
              'steps','initial_parameter_sha256','input_packet_sha256','source_hashes','config')
        return all(base.tree_hash(a[k])==base.tree_hash(b[k]) for k in keys)
    torch.optim.AdamW.step,torch.autograd.backward=step,backward
    records={};started=time.monotonic()
    try:
        ordinary=base.FreshTraining(p,'transformer_mae',seed=263003,device='cuda:0',source_hashes=manifest['source_hashes'])
        ordinary.update();ordinary.update();ordinary_state=ordinary.state();ordinary_pred=ordinary.predict()
        initial_sha=ordinary.initial_parameter_sha256
        for method in common.PLAN['methods']:
            full=FreshSAM(p,method,seed=263003,device='cuda:0',source_hashes=manifest['source_hashes'])
            inactive_before={n:q.detach().cpu().clone() for n,q in full.net.named_parameters()
                             if not n.startswith(('energy.condition1.','energy.condition2.','energy.linear_head.'))}
            assert full.initial_parameter_sha256==initial_sha
            full.update();full.update();full_state=full.state();prediction=full.predict()
            split=FreshSAM(p,method,seed=263003,device='cuda:0',source_hashes=manifest['source_hashes'])
            split.update();one=split.state()
            resume=FreshSAM(p,method,seed=263003,device='cuda:0',resume=one,source_hashes=manifest['source_hashes'])
            resume.update();resumed=resume.state()
            assert base.tree_hash(full_state)==base.tree_hash(resumed)
            assert worker.array_hash(np,prediction)==worker.array_hash(np,resume.predict())
            for name,value in inactive_before.items():
                q=dict(full.net.named_parameters())[name]
                assert q.grad is None and q.detach().cpu().numpy().tobytes()==value.numpy().tobytes()
            assert all(t['active_parameter_tensors']==35 and t['inactive_parameter_tensors']==16
                       and t['active_parameter_scalars']==20450 and t['restore_before_optimizer_exact']
                       and t['optimizer_updates_this_step']==1 and t['FIT_forward_backward_passes_this_step']==2
                       for t in full.trace)
            if method=='rho0_doublepass':
                assert equal_training(ordinary_state,full_state)
                assert worker.array_hash(np,ordinary_pred)==worker.array_hash(np,prediction)
                assert [t['sampled_FIT_indices_sha256'] for t in ordinary.trace]==[t['sampled_FIT_indices_sha256'] for t in full.trace]
                assert [t['FIT_loss'] for t in ordinary.trace]==[t['FIT_loss'] for t in full.trace]
            # Query singleton/permutation is inference-only and cannot mutate complete state.
            before=base.tree_hash(full.state());qx=p['query_x22'][:7]
            grouped=full.predict_z(qx);single=torch.cat([full.predict_z(qx[i:i+1]) for i in range(7)])
            permutation=full.predict_z(qx.flip(0)).flip(0)
            e1=float((grouped-single).abs().max());e2=float((grouped-permutation).abs().max())
            assert torch.allclose(grouped,single,atol=1e-9,rtol=1e-9) and torch.allclose(grouped,permutation,atol=1e-9,rtol=1e-9)
            assert before==base.tree_hash(full.state())
            path=out/method;path.mkdir()
            checkpoint=path/'STATE_two_engineering_updates.pt';saved=full.save(checkpoint)
            request=dict(engineering_audit=True,maximum_steps=2,method=method,seed=263003,
                capsule_manifest_sha256=manifest_sha,source_hashes=manifest['source_hashes'],
                checkpoint=str(checkpoint),checkpoint_sha256=saved['sha256'],
                complete_state_sha256=base.tree_hash(full_state),prediction_array_sha256=worker.array_hash(np,prediction),
                output=str(path/'FRESH_DECODER_RESULT.json'))
            reqpath=path/'FRESH_DECODER_REQUEST.json';common.write(reqpath,request)
            command=[sys.executable,'-X','utf8','-B',str(capsule/'research_worker.py'),
                     '--capsule',str(capsule),'--audit-request',str(reqpath)]
            child=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',timeout=60,
                env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'))
            if child.returncode:raise RuntimeError('Fresh CUDA saved decoder failed:'+child.stderr[-2000:])
            decoded=common.read(request['output'])
            assert decoded['passed'] and decoded['optimizer_updates']==0
            records[method]=dict(same_device_split_resume_complete_state_exact=True,fresh_saved_decoder_exact=True,
                rho0_ordinary_training_state_exact=method=='rho0_doublepass',
                inactive_parameter_bytes_and_None_state_exact=True,active_parameter_tensors=35,
                perturbation_norm=[r['perturbation_norm'] for r in full.trace],
                query_singleton_max_error=e1,query_permutation_max_error=e2,
                state_sha256=base.tree_hash(full_state),prediction_array_sha256=worker.array_hash(np,prediction),
                fresh_decoder_result_sha256=common.sha(request['output']))
        assert counts==dict(actual_AdamW_engineering_steps=10,actual_backward_calls=18)
        _,end_manifest_sha=common.validate_capsule(capsule);assert end_manifest_sha==manifest_sha
        result=dict(schema='cold_sam_CUDA_engineering_gate_v1',passed=True,
            created_at_utc=datetime.now(timezone.utc).isoformat(),capsule_manifest_sha256=manifest_sha,
            source_hashes=manifest['source_hashes'],packet_sha256=manifest['packet']['sha256'],
            scope=common.PLAN['scope'],FIT_rows=1468,query_rows=368,initial_parameter_sha256=initial_sha,
            seed=263003,methods=records,same_device_split_resume_complete_state_exact=True,
            rho0_ordinary_training_state_exact=True,both_fresh_saved_decoders_exact=True,
            counts=counts,research_training_updates=0,query_truth_read=False,score_computed=False,
            device='cuda:0',torch_version=torch.__version__,CUDA_runtime=torch.version.cuda,
            torch_threads=torch.get_num_threads(),source_and_packet_unchanged=True,
            GPU_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
            elapsed_seconds=time.monotonic()-started,independent_research_freeze_created=False,
            limitations=['Two-update engineering contracts only;no SAM quality evidence or research training.',
                         'CPU full query-counterfactual isolation already passed;this gate addsactualsameCUDAresume/decoder checks.'])
        common.write(out/'CUDA_ENGINEERING_GATE.json',result)
        print(json.dumps(dict(passed=True,receipt=str(out/'CUDA_ENGINEERING_GATE.json'),
                             sha256=common.sha(out/'CUDA_ENGINEERING_GATE.json'),counts=counts,research_training_updates=0)))
    except BaseException as error:
        common.write(out/'CUDA_ENGINEERING_GATE_FAILED.json',dict(passed=False,error=repr(error),counts=counts,
            source_hashes=manifest['source_hashes'],packet_sha256=manifest['packet']['sha256'],
            research_training_updates=0,query_truth_read=False))
        raise
    finally:torch.optim.AdamW.step,torch.autograd.backward=old_step,old_backward
if __name__=='__main__':main()
