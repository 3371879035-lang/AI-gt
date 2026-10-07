"""Immutable structural adaptation worker; only nested search labels visible."""
import argparse,os,time,traceback
from pathlib import Path
import numpy as np
from common import read,write,sha,block_network
from adapter import fit,Adapter

def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Terminal job is immutable')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd);start=time.monotonic()
    try:
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Frozen worker source changed')
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Data changed')
        block_network()
        with np.load(j['data'],allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
        if 'query_y' not in data or any(k.startswith(('outer','confirmation','test')) for k in data):raise ValueError('Search boundary')
        m,r=fit(j['graph'],data,j['seed'],j['max_steps']);p=m.predict(data['query_x'],data['query_parent'],data['query_parts'],data['query_ids'])
        m.save(out/'model.pkl');q=Adapter.load(out/'model.pkl').predict(data['query_x'],data['query_parent'],data['query_parts'],data['query_ids'])
        if not np.array_equal(p,q) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid/save-load output')
        np.savez_compressed(out/'prediction.npz',prediction=p,parent=data['query_parent'],query_ids=data['query_ids'])
        r.update(id=j['id'],node_id=j['node_id'],parent=j['parent'],graph=j['graph'],round=j['round'],status='completed',
                 exact_model_replay=True,elapsed_seconds=time.monotonic()-start,data_sha256=j['data_sha256'])
        write(out/'RESULT.json',r);print(j['id']+' completed delta '+str(r['score_delta_vs_same_nested_T2']),flush=True)
    except Exception:write(out/'FAILED.json',{'id':j['id'],'traceback':traceback.format_exc()});raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
