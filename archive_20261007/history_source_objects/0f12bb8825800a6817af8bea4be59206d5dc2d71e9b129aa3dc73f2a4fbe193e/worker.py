"""One-thread absolute-rung worker. Outer data has no query truth."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,pickle,time,traceback
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import read,write,sha,offline,metric,identity
from deep_model import create

def run(path):
    j=read(path);jid=j.get('id',j.get('job_id'));out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Do not repeat a recorded rung')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(out/'WORKER_DRIVER.json',identity(os.getpid()));started=time.monotonic()
    try:
        for name,h in j['sources'].items():
            if sha(Path(__file__).parent/name)!=h:raise ValueError('Frozen source changed '+name)
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Changed data')
        if j.get('parent_checkpoint'):
            if not j.get('parent_checkpoint_sha256') or sha(j['parent_checkpoint'])!=j['parent_checkpoint_sha256']:
                raise ValueError('Changed/missing-hash continuation checkpoint')
        d=dict(np.load(j['data'],allow_pickle=False))
        allowed={'fit_x','fit_y','fit_ids','query_x','query_ids'}
        if j['stage']=='inner':allowed|={'selection_y','parent_prediction'}
        if set(d)!=allowed or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Physical input/roles gate')
        offline();checkpoint=out/'checkpoint.pkl'
        with threadpool_limits(1):
            model=create(j['config']);model.bind_ids(d['fit_ids'],d['query_ids'])
            selection=(d['query_x'],d['selection_y']) if j['stage']=='inner' else None
            target=int(j.get('target_steps',j.get('target_step')))
            bind=dict(data_sha256=j['data_sha256'],sources=j['sources'],stage=j['stage'],fold=j['fold'])
            history=model.advance(d['fit_x'],d['fit_y'],target,selection=selection,fixed=j['stage']=='outer',seed=j['seed'],
                checkpoint_path=checkpoint,parent_checkpoint=j.get('parent_checkpoint'),identity=bind,
                progress=lambda m:write(out/'PROGRESS.json',dict(id=jid,completed_steps=m.completed_steps,selected_steps=m.steps,
                    latest_curve=m.curves[-1],elapsed_seconds=time.monotonic()-started)))
            # The persistent continuation checkpoint still contains the latest state.
            model.select_for_inference();prediction=model.predict(d['query_x'])
            if prediction.shape!=(len(d['query_x']),2) or not np.isfinite(prediction).all() or (prediction<=0).any():raise ValueError('Prediction')
            modelpath=out/'model.pkl';modelpath.write_bytes(pickle.dumps(model,protocol=5))
            if not np.array_equal(prediction,pickle.loads(modelpath.read_bytes()).predict(d['query_x'])):raise ValueError('Save/load')
            np.savez_compressed(out/'prediction.npz',prediction=prediction,query_ids=d['query_ids'])
        result=dict(id=jid,job_id=jid,fold=j['fold'],stage=j['stage'],config=j['config'],steps=history['steps'],
            selected_steps=history['steps'],completed_steps=history['completed_steps'],target_steps=target,
            parameters=history['parameters'],fit_rows=len(d['fit_x']),query_rows=len(d['query_x']),
            data_sha256=j['data_sha256'],sources=j['sources'],prediction_sha256=sha(out/'prediction.npz'),
            model_sha256=sha(modelpath),checkpoint_path=str(checkpoint),checkpoint_sha256=sha(checkpoint),
            elapsed_seconds=time.monotonic()-started,network_blocked=True,CPU_only=True,resource_threads=1,
            outer_query_labels_physically_absent=j['stage']=='outer',official_score_used=False,save_load_exact=True,
            fit_score=history['curves'][-1]['training']['score'],latest_fit_metrics=history['curves'][-1]['training'])
        if j['stage']=='inner':
            result['metrics']=metric(d['selection_y'],prediction);result['inner_score']=result['metrics']['score']
            result['latest_inner_score']=history['curves'][-1]['selection']['score']
            result['matched_local_T2']=metric(d['selection_y'],d['parent_prediction'])
            result['delta_vs_T2']=result['inner_score']-result['matched_local_T2']['score']
            unit=d['selection_y'].mean(0)
            np.savez_compressed(out/'selection_loss_rows.npz',query_ids=d['query_ids'],
                absolute_error=np.abs(d['selection_y']-prediction),parent_absolute_error=np.abs(d['selection_y']-d['parent_prediction']),
                normalized_loss=np.abs(d['selection_y']-prediction)/unit,parent_normalized_loss=np.abs(d['selection_y']-d['parent_prediction'])/unit)
            result['selection_loss_rows']=str(out/'selection_loss_rows.npz')
            result['inner_loss_path']=result['selection_loss_rows']
            result['selection_loss_rows_sha256']=sha(out/'selection_loss_rows.npz')
        write(out/'CURVES.json',history['curves']);write(out/'STAGES.json',history['stage_events'])
        result['curves_sha256']=sha(out/'CURVES.json');result['stage_events_sha256']=sha(out/'STAGES.json')
        write(out/'RESULT.json',result);print(jid+' completed '+str(target),flush=True)
    except Exception:
        write(out/'FAILED.json',dict(id=jid,traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
