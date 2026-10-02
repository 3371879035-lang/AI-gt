"""Invoke the exact base continuation and expose actual latest loss for policy."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,sys,json,hashlib,pickle
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(jobpath):
    j=json.loads(Path(jobpath).read_text(encoding='utf-8-sig'))
    if j['stage']!='inner':raise ValueError('V2 policy worker accepts own-inner only')
    own=Path(j['v2_snapshot'])
    for name,h in j['v2_sources'].items():
        if sha(own/name)!=h:raise ValueError('V2 source changed')
    base=Path(j['snapshot']);sys.path.insert(0,str(base))
    # The original worker sees the original source hashes and original checkpoint
    # identity. No model, loss, lr, seed, initialization, or optimizer code changes.
    from worker import run as base_run
    from common import read,write,metric
    from deep_model import state_hash
    import torch
    base_run(jobpath)
    out=Path(j['out']);r=read(out/'RESULT.json');d=dict(np.load(j['data'],allow_pickle=False))
    cp=Path(r['checkpoint_path']);cp_hash=sha(cp);payload=pickle.loads(cp.read_bytes());model=payload['model']
    latest_hash=state_hash(model.net.state_dict());rng_before=torch.get_rng_state().clone()
    numpy_before=json.dumps(model.rng.bit_generator.state,sort_keys=True)
    if latest_hash!=payload['latest_parameter_sha256']:raise ValueError('Latest continuation state differs')
    pred=model.predict(d['query_x']);latest_metric=metric(d['selection_y'],pred)
    if latest_metric!=read(out/'CURVES.json')[-1]['selection']:raise ValueError('Latest checkpoint inference differs from measured curve')
    if not torch.equal(rng_before,torch.get_rng_state()) or numpy_before!=json.dumps(model.rng.bit_generator.state,sort_keys=True):raise ValueError('Diagnostic inference changed RNG')
    if sha(cp)!=cp_hash or latest_hash!=state_hash(model.net.state_dict()):raise ValueError('Diagnostic changed trained checkpoint')
    unit=d['selection_y'].mean(0);lp=out/'latest_loss_rows.npz'
    np.savez_compressed(lp,query_ids=d['query_ids'],normalized_loss=np.abs(d['selection_y']-pred)/unit,prediction=pred)
    r.update(v2_latest_loss_path=str(lp),v2_latest_loss_sha256=sha(lp),v2_latest_metrics=latest_metric,
        v2_sources=j['v2_sources'],base_training_algorithm_unchanged=True,diagnostic_did_not_change_optimizer_or_RNG=True,
        latest_parameter_sha256=latest_hash,official_or_outer_feedback_used=False,
        scientific_scope='Continuation of the actual existing graph with a repaired allocation rule, not a new model structure')
    write(out/'RESULT.json',r)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);a=parser.parse_args();run(a.job)
