"""Nested-search worker; original selection B and outer folds are absent."""
from pathlib import Path
import os,argparse,time,traceback
import numpy as np
from common import read,write,sha,block_network
from residual import fit,ResidualModel
def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Immutable search job terminal')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);start=time.monotonic()
    try:
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Worker source changed')
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Search input changed')
        block_network()
        with np.load(j['data'],allow_pickle=False) as z:
            if set(z.files)!={'fit_x','fit_y','fit_ids','query_x','query_y','query_ids','fit_parent','fit_parts','query_parent','query_parts'}:raise ValueError('Search field boundary')
            a=[z[k].copy() for k in ('fit_x','fit_y','fit_parent','fit_parts','fit_ids')]
            b=[z[k].copy() for k in ('query_x','query_y','query_parent','query_parts','query_ids')]
        model,result=fit(j['graph'],a,b,j['seed'],max_steps=j['max_steps'])
        prediction=model.predict(b[0],b[2],b[3],b[4]);model.save(out/'model.pkl')
        restored=ResidualModel.load(out/'model.pkl');replay=restored.predict(b[0],b[2],b[3],b[4])
        if not np.array_equal(prediction,replay):raise ValueError('Saved residual prediction changed')
        if not np.isfinite(prediction).all() or (prediction<=0).any():raise ValueError('Invalid model output')
        # Keep failed nonzero treatments visible even if epoch zero wins.
        nonzero=[c for c in result['curves'] if not c.get('parent_control')]
        result.update(id=j['id'],node_id=j['node_id'],parent=j['parent'],graph=j['graph'],round=j['round'],mode='search',
            status='completed',exact_model_replay=True,elapsed_seconds=time.monotonic()-start,
            nonzero_treatment_attempted=bool(nonzero),teacher_cross_fit_verified=True,data_sha256=j['data_sha256'])
        np.savez_compressed(out/'prediction.npz',prediction=prediction,parent=b[2],query_ids=b[4])
        write(out/'RESULT.json',result);print(j['id']+' '+str(result['score_delta_vs_same_nested_T2']),flush=True)
    except Exception:write(out/'FAILED.json',{'id':j['id'],'traceback':traceback.format_exc()});raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
