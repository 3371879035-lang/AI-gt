"""One-thread, label-blind outer worker with immutable sources."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import pickle
import time
import traceback
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import sha, read, write, offline, metric
from router import create


def run(path):
    job = read(path)
    out = Path(job['out'])
    out.mkdir(parents=True, exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():
        raise RuntimeError('Completed/failed task cannot be repeated silently')
    lock = out/'RUN.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    start = time.monotonic()
    try:
        for name, digest in job['sources'].items():
            if sha(Path(__file__).parent/name) != digest:
                raise ValueError('Frozen source changed: '+name)
        if sha(job['data']) != job['data_sha256']:
            raise ValueError('Worker data changed')
        data = dict(np.load(job['data'], allow_pickle=False))
        expected = {'fit_x','fit_y','fit_ids','query_x','query_ids'}
        if job['stage'] == 'inner':
            expected |= {'selection_y','parent_prediction'}
        if set(data) != expected:
            raise ValueError('Input contains forbidden fields')
        if set(data['fit_ids']) & set(data['query_ids']):
            raise ValueError('FIT/query overlap')
        offline()
        with threadpool_limits(1):
            model = create(job['config'])
            if job['config']['method'] in ('warm_t2','pair_warm'):
                model.bind_context(job['context'],job['context_sha256'])
                if model.capsule['audit_binding']['data_sha256']!=job['data_sha256']:
                    raise ValueError('Actual own-FIT capsule/data binding')
            selection = (data['query_x'],data['selection_y']) if job['stage']=='inner' else None
            history = model.fit(data['fit_x'],data['fit_y'],selection=selection,
                                fixed=job.get('fixed_steps'),seed=job['seed'])
            prediction = model.predict(data['query_x'])
            if prediction.shape != (len(data['query_x']),2) or not np.isfinite(prediction).all() or (prediction<=0).any():
                raise ValueError('Invalid predictions')
            model_path = out/'model.pkl'
            model_path.write_bytes(pickle.dumps(model,protocol=5))
            if not np.array_equal(prediction,pickle.loads(model_path.read_bytes()).predict(data['query_x'])):
                raise ValueError('Save/load predictions differ')
            np.savez_compressed(out/'prediction.npz',prediction=prediction,query_ids=data['query_ids'])
        result = dict(id=job['id'],fold=job['fold'],stage=job['stage'],config=job['config'],
                      steps=int(history['steps']),parameters=history.get('parameters'),
                      fit_rows=len(data['fit_x']),query_rows=len(data['query_x']),
                      data_sha256=job['data_sha256'],sources=job['sources'],
                      prediction_sha256=sha(out/'prediction.npz'),model_sha256=sha(model_path),
                      elapsed_seconds=time.monotonic()-start,network_blocked=True,
                      outer_query_labels_physically_absent=job['stage']=='outer',
                      official_score_used=False,save_load_exact=True)
        if job['stage']=='inner':
            result['metrics']=metric(data['selection_y'],prediction)
            result['matched_local_T2']=metric(data['selection_y'],data['parent_prediction'])
            result['delta_vs_T2']=result['metrics']['score']-result['matched_local_T2']['score']
        write(out/'CURVES.json',history['curves'])
        if 'stage_events' in history:
            write(out/'STAGES.json', history['stage_events'])
            result['stage_events_sha256'] = sha(out/'STAGES.json')
        result['curves_sha256'] = sha(out/'CURVES.json')
        write(out/'RESULT.json',result)
        print(job['id']+' completed',flush=True)
    except Exception:
        write(out/'FAILED.json',dict(id=job['id'],traceback=traceback.format_exc()))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',required=True)
    run(parser.parse_args().job)
