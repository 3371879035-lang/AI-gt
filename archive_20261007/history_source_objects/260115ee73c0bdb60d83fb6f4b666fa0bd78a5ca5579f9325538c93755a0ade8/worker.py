"""Physical query-truth-free one-thread worker; checkpoint selection is external."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,pickle,time,traceback,hashlib
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import read,write,sha,offline,metric,identity
from association_model import create,main_state_hash
from column_runtime import state_hash

def run(path):
    j=read(path);jid=j['id'];out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Do not repeat a recorded rung')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(out/'WORKER_DRIVER.json',identity(os.getpid()));started=time.monotonic()
    try:
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Frozen source '+n)
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Frozen data')
        if j.get('parent_checkpoint') and sha(j['parent_checkpoint'])!=j.get('parent_checkpoint_sha256'):raise ValueError('Frozen parent checkpoint')
        d=dict(np.load(j['data'],allow_pickle=False))
        if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'} or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Physical blind data/roles')
        offline()
        with threadpool_limits(1):
            m=create(j['config']);m.bind_ids(d['fit_ids'],d['query_ids'])
            bind=dict(data_sha256=j['data_sha256'],sources=j['sources'],stage=j['stage'],fold=j['fold'],config=j['config'],seed=j['seed'])
            history=m.advance(d['fit_x'],d['fit_y'],int(j['target_steps']),selection=None,fixed=True,seed=j['seed'],checkpoint_path=out/'checkpoint.pkl',parent_checkpoint=j.get('parent_checkpoint'),identity=bind,progress=lambda model:write(out/'PROGRESS.json',dict(id=jid,completed_steps=model.completed_steps,FIT_curve=model.curves[-1],query_truth_physically_absent=True,elapsed_seconds=time.monotonic()-started)))
            prediction=m.predict(d['query_x']);modelpath=out/'model.pkl';modelpath.write_bytes(pickle.dumps(m,protocol=5))
            restored=pickle.loads(modelpath.read_bytes());rp=restored.predict(d['query_x'])
            if not np.array_equal(prediction,rp):raise ValueError('Save/load prediction')
            if not np.array_equal(prediction[:,0],d['query_x'][:,22]):raise ValueError('Old Iron changed')
            np.savez_compressed(out/'prediction.npz',prediction=prediction,query_ids=d['query_ids'])
        write(out/'CURVES.json',history['curves']);write(out/'STAGES.json',history['stage_events'])
        pk=pickle.loads((out/'checkpoint.pkl').read_bytes())
        optbytes=pickle.dumps(pk['optimizer'],protocol=5);rngbytes=pickle.dumps((pk['numpy_rng'],pk['torch_rng']),protocol=5)
        result=dict(id=jid,stage=j['stage'],fold=j['fold'],config=j['config'],steps=history['steps'],completed_steps=history['completed_steps'],target_steps=j['target_steps'],fit_rows=len(d['fit_x']),query_rows=len(d['query_x']),sources=j['sources'],data_sha256=j['data_sha256'],model_sha256=sha(modelpath),checkpoint_path=str(out/'checkpoint.pkl'),checkpoint_sha256=sha(out/'checkpoint.pkl'),prediction_sha256=sha(out/'prediction.npz'),curves_sha256=sha(out/'CURVES.json'),stage_events_sha256=sha(out/'STAGES.json'),latest_parameter_sha256=state_hash(m.net.state_dict()),main_parameter_sha256=main_state_hash(m.net),optimizer_state_sha256=hashlib.sha256(optbytes).hexdigest(),resume_rng_state_sha256=hashlib.sha256(rngbytes).hexdigest(),preprocessing_sha256=m.pre.digest(),latest_fit_metrics=history['curves'][-1]['training'],worker_query_truth_physically_absent=True,query_labels_in_optimizer=False,external_checkpoint_selection=True,official_score_used=False,network_blocked=True,CPU_only=True,resource_threads=1,save_load_exact=True,old_Iron_exact=True,selection_prediction_branch='matched_correct_support',wrong_branch_metric_reward_used=False,optimizer_tree_sha256=pk['optimizer_tree_sha256'],rng_tree_sha256=pk['rng_tree_sha256'],elapsed_seconds=time.monotonic()-started)
        write(out/'RESULT.json',result);print(jid+' completed '+str(j['target_steps']),flush=True)
    except Exception:
        write(out/'FAILED.json',dict(id=jid,traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
