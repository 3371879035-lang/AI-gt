"""Refit frozen choices without any outer query target fields."""
import argparse,os,time,traceback
from pathlib import Path
import numpy as np
from common import read,write,sha,block_network,disjoint
from adapter import Adapter,optimize

def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Terminal job')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd);start=time.monotonic()
    try:
        for name,h in j['sources'].items():
            if sha(Path(__file__).parent/name)!=h:raise ValueError('Source changed')
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Frozen input changed')
        block_network()
        with np.load(j['data'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
        if any(k in d for k in ('query_y','y','valid_y','outer_y','test_y')):raise ValueError('Query targets present')
        disjoint(d['fit_ids'],d['query_ids']);m=Adapter(j['graph'],d,j['seed'])
        optimize(m,j['steps'],callback=None,seed=j['seed']);m.mix=j['mix']
        pred=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);m.save(out/'model.pkl')
        replay=Adapter.load(out/'model.pkl').predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
        if not np.array_equal(pred,replay) or not np.isfinite(pred).all():raise ValueError('Save/load mismatch')
        np.savez_compressed(out/'prediction.npz',prediction=pred,parent=d['query_parent'],query_ids=d['query_ids'])
        write(out/'RESULT.json',{'status':'completed','id':j['id'],'fold':j['fold'],'role':j['role'],'graph':j['graph'],
             'steps':j['steps'],'mix':j['mix'],'seed':j['seed'],'query_targets_present':False,'no_outer_early_stopping':True,
             'exact_model_replay':True,'prediction_sha256':sha(out/'prediction.npz'),'elapsed_seconds':time.monotonic()-start})
    except Exception:write(out/'FAILED.json',{'id':j['id'],'traceback':traceback.format_exc()});raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
