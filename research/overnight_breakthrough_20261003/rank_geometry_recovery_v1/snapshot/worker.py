"""One-thread physical query-truth-free geometry training worker."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,pickle,time,traceback
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import read,write,sha,offline
from resource_gate import identity
from adapter import create
from model import state_hash

def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise ValueError('Never repeat a recorded actual rung')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);write(out/'WORKER_DRIVER.json',identity());started=time.monotonic()
    try:
        if any('truth' in k or 'selection' in k for k in j):raise ValueError('Physical worker packet cannot contain selection metadata')
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Frozen source '+n)
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Frozen blind FIT/query data')
        if j.get('parent_checkpoint') and sha(j['parent_checkpoint'])!=j['parent_checkpoint_sha256']:raise ValueError('Actual resume source')
        d=dict(np.load(j['data'],allow_pickle=False))
        if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'} or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Physical 5-key blind roles')
        offline()
        with threadpool_limits(1):
            m=create(j['config']).bind_ids(d['fit_ids'],d['query_ids'])
            bind=dict(data_sha256=j['data_sha256'],sources=j['sources'],stage=j['stage'],fold=j['fold'],config=j['config'],seed=j['seed'])
            history=m.advance(d['fit_x'],d['fit_y'],j['target_steps'],selection=None,fixed=True,seed=j['seed'],checkpoint_path=out/'checkpoint.pkl',parent_checkpoint=j.get('parent_checkpoint'),identity=bind,
                progress=lambda model:write(out/'PROGRESS.json',dict(id=j['id'],completed_steps=model.completed_steps,last_complete_FIT_curve=model.curves[-1],worker_query_truth_physically_absent=True)))
            prediction=m.predict(d['query_x'],d['query_ids']);mp=out/'model.pkl';mp.write_bytes(pickle.dumps(m,protocol=5));restored=pickle.loads(mp.read_bytes())
            if not np.array_equal(prediction,restored.predict(d['query_x'],d['query_ids'])):raise ValueError('Saved model forward exact')
            if j['config']['origin']!='dual' and not np.array_equal(prediction[:,0],d['query_x'][:,22]):raise ValueError('OldIron exact')
            np.savez_compressed(out/'prediction.npz',prediction=prediction,query_ids=d['query_ids'])
        write(out/'CURVES.json',history['curves']);write(out/'STAGES.json',history['stage_events']);pk=pickle.loads((out/'checkpoint.pkl').read_bytes())
        result=dict(id=j['id'],stage=j['stage'],fold=j['fold'],config=j['config'],completed_steps=history['completed_steps'],steps=history['completed_steps'],target_steps=j['target_steps'],
            sources=j['sources'],data_sha256=j['data_sha256'],seed=j['seed'],fit_rows=len(d['fit_x']),query_rows=len(d['query_x']),
            model_sha256=sha(mp),checkpoint_path=str(out/'checkpoint.pkl'),checkpoint_sha256=sha(out/'checkpoint.pkl'),prediction_sha256=sha(out/'prediction.npz'),
            curves_sha256=sha(out/'CURVES.json'),stage_events_sha256=sha(out/'STAGES.json'),latest_parameter_sha256=state_hash(m.net.state_dict()),preprocessing_sha256=m.pre.digest(),
            optimizer_tree_sha256=pk['optimizer_tree_sha256'],rng_tree_sha256=pk['rng_tree_sha256'],latest_fit_metrics=history['curves'][-1]['training'],
            worker_query_truth_physically_absent=True,query_labels_in_optimizer=False,external_checkpoint_selection=True,
            prediction_branch='literal_lawful_FIT_values',FIT_RNC_or_MAE_not_external_reward=True,old_Iron_exact=j['config']['origin']!='dual',
            save_load_exact=True,CPU_only=True,resource_threads=1,network_blocked=True,official_score_used=False,elapsed_seconds=time.monotonic()-started)
        write(out/'RESULT.json',result);print(j['id']+' completed '+str(j['target_steps']),flush=True)
    except Exception:write(out/'FAILED.json',dict(id=j['id'],traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
