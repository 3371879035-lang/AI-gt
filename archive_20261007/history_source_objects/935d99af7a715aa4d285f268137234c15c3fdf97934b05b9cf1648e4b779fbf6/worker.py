"""One-thread immutable-source worker. Outer schema contains no query truth."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,pickle,socket,time,traceback
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from rfr_model import RFRModel,metric
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def run(path):
    job=json.loads(Path(path).read_text(encoding='utf-8'));out=Path(job['out']);out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ('RESULT.json','FAILED.json','RUN.lock')):raise RuntimeError('Existing job cannot repeat')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);start=time.monotonic()
    try:
        for name,digest in job['sources'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Frozen source mismatch: '+name)
        if sha(job['data'])!=job['data_sha256']:raise ValueError('Frozen data mismatch')
        with np.load(job['data'],allow_pickle=False) as archive:
            expected={'fit_x','fit_y','fit_ids','query_x','query_ids'}
            if job['stage']=='inner':expected|={'selection_y','parent_prediction'}
            if set(archive.files)!=expected:raise ValueError('Forbidden worker schema')
            data={k:archive[k].copy() for k in archive.files}
        if set(data['fit_ids'])&set(data['query_ids']):raise ValueError('FIT/query overlap')
        def block(*a,**k):raise RuntimeError('Offline model worker')
        socket.socket.connect=block;socket.create_connection=block;socket.getaddrinfo=block
        selection=(data['query_x'],data['selection_y']) if job['stage']=='inner' else None
        if job['stage']=='outer' and job.get('fixed_steps') is None:raise ValueError('Outer requires frozen completed depth')
        with threadpool_limits(1):
            model=RFRModel(job['config']);hist=model.fit(data['fit_x'],data['fit_y'],selection=selection,
                                                     fixed=job.get('fixed_steps'),seed=job['seed'],fit_ids=data['fit_ids'])
            pred=model.predict(data['query_x']);modelpath=out/'model.pkl';modelpath.write_bytes(pickle.dumps(model,protocol=5))
            if not np.array_equal(pred,pickle.loads(modelpath.read_bytes()).predict(data['query_x'])):raise ValueError('Save/load mismatch')
        np.savez_compressed(out/'prediction.npz',prediction=pred,query_ids=data['query_ids'])
        if job.get('rebuild_prefix'):
            previous=Path(job['rebuild_prefix'])
            if sha(previous)!=job['rebuild_prefix_sha256']:raise ValueError('Changed completed prefix')
            prefix=json.loads(previous.read_text(encoding='utf-8'))
            if hist['curves'][:len(prefix)]!=prefix:raise ValueError('Same-start deeper prefix differs')
        write(out/'CURVES.json',hist['curves'])
        result=dict(id=job['id'],fold=job['fold'],stage=job['stage'],config=job['config'],steps=hist['steps'],
                    elapsed_seconds=time.monotonic()-start,fit_rows=len(data['fit_x']),query_rows=len(data['query_x']),
                    sources=job['sources'],data_sha256=job['data_sha256'],model_sha256=sha(modelpath),
                    prediction_sha256=sha(out/'prediction.npz'),save_load_exact=True,query_labels_physically_absent=job['stage']=='outer',
                    external_data_used=False,external_weights_used=False,teacher_slots_read=False,official_score_used_for_fit=False)
        import sys
        result['high_precision_fallbacks']=getattr(sys.modules.get('high_precision'),'EVENTS',[])
        result['original_head_stationarity_threshold']=1e-8
        result['curves_sha256']=sha(out/'CURVES.json')
        result['completed_checkpoints']=[int(row['step']) for row in hist['curves']]
        result['same_start_prefix_rebuilt']=bool(job.get('rebuild_prefix'))
        result['completed_prefix_exact']=bool(job.get('rebuild_prefix'))
        if job['stage']=='inner':
            result.update(metrics=metric(data['selection_y'],pred),matched_local_T2=metric(data['selection_y'],data['parent_prediction']))
            result['delta_vs_T2']=result['metrics']['score']-result['matched_local_T2']['score']
        write(out/'RESULT.json',result);print(job['id']+' complete',flush=True)
    except Exception:
        write(out/'FAILED.json',dict(id=job['id'],traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args();run(a.job)
