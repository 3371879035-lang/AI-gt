"""Blind workers have FIT labels; inner selector alone receives selection labels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,pickle,time,traceback
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import ROOT,sha,read,write,offline,metric
from models import create
def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if (out/'RESULT.json').exists() or (out/'RUN.lock').exists():raise RuntimeError('Job already started')
    lock=out/'RUN.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Frozen source changed')
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Changed worker data')
        d=dict(np.load(j['data'],allow_pickle=False));expected={'fit_x','fit_y','fit_ids','query_x','query_ids'}
        if j['stage']=='inner':expected|={'selection_y','parent_prediction'}
        if set(d)!=expected:raise ValueError('Forbidden label or input field')
        if set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Query row enters FIT')
        offline()
        with threadpool_limits(1):
            model=create(j['config']);selection=(d['query_x'],d['selection_y']) if j['stage']=='inner' else None
            history=model.fit(d['fit_x'],d['fit_y'],selection=selection,fixed=j.get('fixed_steps'),seed=j['seed'])
            pred=model.predict(d['query_x']);model_path=out/'model.pkl'
            model_path.write_bytes(pickle.dumps(model,protocol=5));restored=pickle.loads(model_path.read_bytes())
            if not np.array_equal(pred,restored.predict(d['query_x'])):raise ValueError('Checkpoint replay differs')
            if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Invalid model output')
            np.savez_compressed(out/'prediction.npz',prediction=pred,query_ids=d['query_ids'])
        result=dict(id=j['id'],fold=j['fold'],config=j['config'],seed=j['seed'],stage=j['stage'],status='completed',steps=history['steps'],fit_rows=len(d['fit_x']),query_rows=len(d['query_x']),
            data_sha256=j['data_sha256'],sources=j['sources'],model_sha256=sha(model_path),prediction_sha256=sha(out/'prediction.npz'),parameters=history.get('parameters'),query_labels_in_optimizer=False,network_blocked=True,official_feedback_used=False,elapsed_seconds=time.monotonic()-start)
        if j['stage']=='inner':
            result['metrics']=metric(d['selection_y'],pred);result['matched_local_T2']=metric(d['selection_y'],d['parent_prediction'])
            result['score_delta']=result['metrics']['score']-result['matched_local_T2']['score']
        write(out/'CURVES.json',history['curves']);write(out/'RESULT.json',result)
        print(j['id']+' completed '+str(result.get('score_delta','blind')),flush=True)
    except Exception:write(out/'FAILED.json',dict(id=j['id'],traceback=traceback.format_exc()));raise
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
