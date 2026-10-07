"""One actual admitted FIT-only segment. No transport or auto continuation."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import socket
import time
from candidate_contract import validate_binding,require,file_sha,verify_ref


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def arguments():
    p=argparse.ArgumentParser()
    for k in ('request','request-sha256','admission','admission-sha256','outdir'):p.add_argument('--'+k,required=True)
    return p.parse_args()


def run(args):
    root=Path(__file__).resolve().parent;out=Path(args.outdir).resolve()
    require(not out.exists(),'New independent output directory only');out.mkdir(parents=True)
    identity=dict(pid=os.getpid(),host=socket.gethostname(),entrypoint=str(Path(__file__).resolve()),
                  argv_request=args.request,engineering_or_scientific='not_yet_validated')
    write_json(out/'DRIVER_IDENTITY.json',identity)
    start=time.perf_counter();gpu_initialized=False;completed_updates=0
    try:
        request_ref=dict(path=str(Path(args.request).resolve()),sha256=args.request_sha256)
        admission_ref=dict(path=str(Path(args.admission).resolve()),sha256=args.admission_sha256)
        binding=json.loads(verify_ref(request_ref).read_text(encoding='utf-8'))
        admitted=validate_binding(binding,root,admission_ref,request_ref)
        # All file hashes/schema/gates checked above, before importing torch.
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        import torch
        import numpy as np
        from candidate_engine import CandidateEngine,digest
        device='cuda:0' if 'cuda' in binding['mode'] or binding['mode'].startswith('scientific_') else 'cpu'
        if device.startswith('cuda'):
            require(torch.cuda.is_available() and torch.cuda.device_count()==1,'One explicitly visible dedicated GPU')
            torch.cuda.set_device(0);gpu_initialized=True
        torch.set_num_threads(1)
        fx=torch.load(binding['FIT_features']['path'],map_location='cpu',weights_only=True)
        fy=torch.load(binding['FIT_targets']['path'],map_location='cpu',weights_only=True)
        require(isinstance(fx,torch.Tensor) and isinstance(fy,torch.Tensor),'Literal FIT tensors only')
        ids=json.loads(Path(binding['ordered_FIT_ids']['path']).read_text(encoding='utf-8'))
        require(isinstance(ids,list) and len(ids)==len(fx) and len(set(map(str,ids)))==len(ids),'Exact distinct ordered FIT IDs')
        engine=CandidateEngine(binding,fx,fy,device,root,admission_ref,request_ref)
        if binding['from_step']:
            checkpoint=torch.load(binding['resume_checkpoint']['path'],map_location='cpu',weights_only=True)
            engine.restore(checkpoint)
        initial=engine.snapshot();points=[];trace=[]
        def save_point():
            checkpoint=engine.snapshot();name=f'step_{engine.step:06d}'
            pt=out/(name+'.pt');torch.save(checkpoint,pt)
            pred=engine.predict(fx);npz=out/(name+'_FIT_decode.npz')
            np.savez_compressed(npz,prediction=pred.numpy())
            stat=out/(name+'_FIT_statistics.json');write_json(stat,engine.fit_statistics())
            points.append(dict(step=engine.step,checkpoint=dict(path=str(pt),sha256=file_sha(pt),complete_state_sha256=checkpoint['complete_state_sha256']),
                FIT_decode=dict(path=str(npz),sha256=file_sha(npz)),statistics=dict(path=str(stat),sha256=file_sha(stat))))
        save_point()
        while engine.step<binding['to_step']:
            trace.append(engine.update());completed_updates+=1
            if admitted['engineering_only'] or engine.step in (500,2000,6000) or engine.step==binding['to_step']:save_point()
        tracep=out/'SCALAR_TRACE.json';write_json(tracep,dict(schema='coefficient_scalar_trace_v1',samples=trace,
            scope_id=binding['scope_id'],arm=binding['arm'],request_ref=request_ref))
        terminal=engine.snapshot()
        result=dict(schema='coefficient_candidate_worker_receipt_v1',status='completed',simulation_only=False,
            engineering_only=admitted['engineering_only'],scope_id=binding['scope_id'],scope_kind=binding['scope_kind'],arm=binding['arm'],
            from_step=binding['from_step'],completed_step=engine.step,new_updates=completed_updates,global_updates=engine.step,counts=engine.counts,
            proposal=binding['proposal'],source_hashes=binding['source_hashes'],request=request_ref,root_admission=admission_ref,
            actor_decision=binding.get('actor_decision'),initial_complete_state_sha256=initial['complete_state_sha256'],
            initial_model_sha256=digest(initial['computational_state']['model']),initial_optimizer_sha256=digest(initial['computational_state']['optimizer']),
            initial_RNG_sha256=digest(initial['computational_state']['RNG']),initial_rowgenerator_sha256=digest(initial['computational_state']['row_generator']),
            terminal_complete_state_sha256=terminal['complete_state_sha256'],checkpoint_records=points,
            scalar_trace=dict(path=str(tracep),sha256=file_sha(tracep)),query_features_physically_absent=True,query_truth_physically_absent=True,
            gpu_initialized=gpu_initialized,actual_device=device,actual_runtime=engine.runtime,
            elapsed_seconds=time.perf_counter()-start,statistics_hash_sync_seconds=engine.hash_seconds,identity=identity,
            awaiting_actual_actor_decision=not admitted['engineering_only'],automatic_next_segment=False)
        write_json(out/'RESULT.json',result)
        return result
    except Exception as error:
        write_json(out/'FAILED.json',dict(schema='coefficient_worker_failure_v1',status='failed',error=repr(error),
            gpu_initialized=gpu_initialized,actual_completed_updates=completed_updates,elapsed_seconds=time.perf_counter()-start,
            failure_is_not_negative_model_score=True,identity=identity))
        raise


if __name__=='__main__':
    result=run(arguments());print(json.dumps(dict(status=result['status'],new_updates=result['new_updates'],engineering_only=result['engineering_only'])))
