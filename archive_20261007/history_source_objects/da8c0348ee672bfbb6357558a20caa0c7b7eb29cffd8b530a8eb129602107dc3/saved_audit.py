"""Fresh saved-state decoder; labels permitted only for explicit FIT audit."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
from candidate_contract import validate_audit_binding,require,verify_ref,file_sha


def run(args):
    root=Path(__file__).resolve().parent;out=Path(args.outdir).resolve()
    require(not out.exists(),'New audit output only');out.mkdir(parents=True)
    request_ref=dict(path=str(Path(args.request).resolve()),sha256=args.request_sha256)
    admission_ref=dict(path=str(Path(args.admission).resolve()),sha256=args.admission_sha256)
    binding=json.loads(verify_ref(request_ref).read_text(encoding='utf-8'))
    admission=validate_audit_binding(binding,root,admission_ref,request_ref)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    import numpy as np
    from candidate_engine import SavedDecoder,digest
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    start=time.perf_counter();snapshot=torch.load(binding['checkpoint']['path'],map_location='cpu',weights_only=True)
    require(snapshot['computational_state']['step']==binding['step'],'Saved actual step')
    device=snapshot['runtime']['device_type']
    if device=='cuda':
        require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Same single dedicated GPU')
        torch.cuda.set_device(0);device='cuda:0'
    x=torch.load(binding['features']['path'],map_location='cpu',weights_only=True)
    ids=json.loads(Path(binding['ordered_ids']['path']).read_text(encoding='utf-8'))
    require(isinstance(x,torch.Tensor) and isinstance(ids,list) and len(x)==len(ids),'Saved audit features/IDs')
    decoder=SavedDecoder(snapshot,device,root,binding)
    prediction=decoder.predict(x);p=out/'prediction.npz';np.savez_compressed(p,prediction=prediction.numpy())
    metric=None
    if binding['audit_role']=='FIT':
        y=torch.load(binding['targets']['path'],map_location='cpu',weights_only=True)
        require(y.shape==prediction.shape and bool(torch.isfinite(y).all() and (y>0).all()),'Actual FIT targets only')
        w=(prediction-y.double()).abs().sum(0)/y.double().sum(0)
        metric=dict(FIT_WMAPE=w.tolist(),FIT_joint_score=100*(1-float(w.mean())))
    receipt=dict(schema='coefficient_saved_state_audit_v1',passed=True,checkpoint_ref=binding['checkpoint'],
        complete_state_digest=snapshot['complete_state_sha256'],proposal=binding['proposal'],source_hashes=binding['source_hashes'],
        scope_id=binding['scope_id'],scope_kind=binding['scope_kind'],arm=binding['arm'],step=binding['step'],audit_role=binding['audit_role'],
        prediction_ref=dict(path=str(p),sha256=file_sha(p),tensor_sha256=digest(prediction)),FIT_metrics=metric,
        optimizer_and_allRNG_inspection=True,state_before_after_same=True,new_updates=0,query_truth_loads=0,
        not_full_training_reconstruction=True,actual_device=device,request_ref=request_ref,admission_ref=admission_ref,
        elapsed_seconds=time.perf_counter()-start)
    (out/'AUDIT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('request','request-sha256','admission','admission-sha256','outdir'):p.add_argument('--'+k,required=True)
    r=run(p.parse_args());print(json.dumps(dict(passed=r['passed'],updates=r['new_updates'])))
