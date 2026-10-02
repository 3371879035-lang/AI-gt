"""One pinned canonical/member FIT job. Query targets never enter this process."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,time,traceback
from common import read,save,identity,sha,verify_sources,module,offline,capsule,fingerprint

def member(job,session,out):
    import numpy as np,torch
    z=capsule(job,session);dist=module('_strict_nested_member',Path(session['snapshot'])/'distribution.py');mjob=job['member_job']
    expected=fingerprint(dict(job=mjob,fit_indices=z['fit_idx'].tolist(),data=session['dataset_sha256'],source=session['warm_source_sha256']))
    if expected!=job['identity']:raise ValueError('Exact historical member identity changed')
    _,d=dist.fit_predict(mjob['recipe'],z['fit_x'],z['fit_y'],z['fit_x'][:4],seed=mjob['seed'],feature_names=z['names'].tolist())
    c=dist.EXPORTED_CHECKPOINT;weights=out/'weights.pt';torch.save(c,weights)
    p=dist.validate_recipe(c['recipe']);cols=[z['names'].tolist().index(n) for n in p['input_features']]
    net=dist._model(len(cols),np.ones((2,2)),c['cols'],p,c['seed']);net.load_state_dict(c['state_dict']);net.eval()
    x=(z['query_x'][:,cols]-np.asarray(c['center']))/np.asarray(c['scale'])
    def forward():
        with torch.no_grad():q=np.concatenate([net(torch.tensor(x[i:i+p['batch_size']],dtype=torch.float32)).numpy() for i in range(0,len(x),p['batch_size'])])
        return q[:,0,1] if q.ndim==3 else q[:,0]
    q=forward()
    restored=torch.load(weights,map_location='cpu',weights_only=True);net.load_state_dict(restored['state_dict'])
    if not np.array_equal(q,forward()) or not np.isfinite(q).all() or (q<=0).any():raise ValueError('Member saved-forward/validity gate')
    prediction=out/'prediction.npz';np.savez_compressed(prediction,query_ids=z['query_ids'],query_idx=z['query_idx'],prediction=q)
    meta=dict(identity=expected,fit_idx=z['fit_idx'].tolist(),query_idx=z['query_idx'].tolist(),job=mjob,
        source_sha256=session['warm_source_sha256'],weights_sha256=sha(weights),epochs=int(d['selected_epochs']),
        capsule_sha256=job['capsule_sha256'],evaluation_labels_used=False,query_labels_physically_absent=True,
        inner_train_global_idx=z['fit_idx'][d['inner_train_indices']].tolist(),inner_stop_global_idx=z['fit_idx'][d['inner_stop_indices']].tolist(),
        epoch_selection='Supplied calFIT internal selection then fresh calFIT refit; no calQuery label',saved_forward_exact=True)
    mp=out/'MODEL.json';save(mp,meta)
    return dict(kind='member',member_identity=expected,metadata_path=str(mp),metadata_sha256=sha(mp),weights_path=str(weights),weights_sha256=sha(weights),prediction_path=str(prediction),prediction_sha256=sha(prediction),saved_forward_exact=True,new_training_started=True)

def run(jobpath):
    # Identity is recorded before session, target or model work.
    job=read(jobpath);out=Path(job['out']);out.mkdir(parents=True,exist_ok=True)
    save(out/'WORKER.json',dict(**identity(),source_sha256=sha(__file__),source=str(Path(__file__).resolve()),started_epoch=time.time()))
    import psutil
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start=time.monotonic()
    try:
        if (out/'RESULT.json').exists():raise ValueError('Completed training must not be repeated')
        if (out/'FAILED.json').exists():raise ValueError('Failed evidence preserved; explicit new recovery required')
        session=read(job['session']);verify_sources(session);offline()
        if session['job_sha256'].get(str(Path(jobpath)))!=sha(jobpath):raise ValueError('Frozen job changed')
        import torch
        torch.set_num_threads(1)
        if job['kind']=='canonical':
            capsule(job,session)
            from canonical_capsule import build
            r=build(job,session)
        elif job['kind']=='member':r=member(job,session,out)
        else:raise ValueError('Unknown finite cache job')
        verify_sources(session)
        r.update(job_id=job['id'],status='completed',job_sha256=sha(jobpath),source_hashes=session['sources'],capsule_sha256=job['capsule_sha256'],elapsed_seconds=time.monotonic()-start)
        save(out/'RESULT.json',r)
    except Exception:
        save(out/'FAILED.json',dict(job_id=job['id'],source_sha256=sha(__file__),traceback=traceback.format_exc(),partial_preserved=True));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args();run(a.job)
