"""Only FIT teachers/labels enter expert training; inner query labels select steps."""
import argparse,os,time,traceback
from pathlib import Path
import numpy as np
from common import read,write,sha,block_network
from sensitivity_context_model import fit,SensitivityModel

def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Terminal job')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);start=time.monotonic()
    try:
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Frozen source changed')
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Inner input changed')
        block_network()
        with np.load(j['data'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
        m,r=fit(j['graph'],d,j['seed'],j['max_steps']);p=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'],d['query_sensitivity'])
        m.save(out/'model.pkl');q=SensitivityModel.load(out/'model.pkl').predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'],d['query_sensitivity'])
        if not np.array_equal(p,q) or not np.isfinite(p).all():raise ValueError('Prediction/replay mismatch')
        np.savez_compressed(out/'prediction.npz',prediction=p,parent=d['query_parent'],query_ids=d['query_ids'])
        r.update(id=j['id'],node_id=j['node_id'],parent=j['parent'],graph=j['graph'],round=j['round'],status='completed',
            exact_model_replay=True,elapsed_seconds=time.monotonic()-start,data_sha256=j['data_sha256'])
        write(out/'RESULT.json',r);print(j['id']+' completed',flush=True)
    except Exception:
        write(out/'FAILED.json',{'id':j['id'],'traceback':traceback.format_exc()});raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
