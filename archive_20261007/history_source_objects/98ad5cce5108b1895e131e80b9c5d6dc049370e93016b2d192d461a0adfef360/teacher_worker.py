"""Actual cold training: worker only receives FIT labels and unlabeled query."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,argparse,importlib.util,time,traceback
from pathlib import Path
import numpy as np
from evidence import ROOT,read,write,sha,block_network,checked_load
from sensitivity import derive
def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Teacher job already terminal')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);start=time.monotonic()
    try:
        for n,h in j['sources'].items():
            if sha(ROOT/n)!=h:raise ValueError('Frozen worker source changed: '+n)
        for p,h in j['source_contract'].items():
            if sha(p)!=h:raise ValueError('Frozen T2 origin changed')
        d=checked_load(j['data'],j['data_sha256'])
        if set(d)!=set(['fit_x','fit_y','fit_ids','query_x','query_ids','names']):raise ValueError('Forbidden teacher fields')
        x,y,ids,q,qids,names=[d[k] for k in ('fit_x','fit_y','fit_ids','query_x','query_ids','names')]
        if set(ids)&set(qids) or y.shape!=(len(x),2) or not np.isfinite(y).all():raise ValueError('Teacher training boundary')
        block_network();bank=out/'restricted_bank';bank.mkdir(exist_ok=True)
        np.savez_compressed(bank/'dataset.npz',X=np.r_[x,q],y=np.r_[y,np.full((len(q),2),np.nan)],ids=np.r_[ids,qids],names=names)
        write(bank/'protocol.json',dict(dataset_sha256=sha(bank/'dataset.npz'),feature_names=names.tolist(),query_labels_physically_absent=True,official_source_hashes=j['official_source_hashes']))
        spec=importlib.util.spec_from_file_location('_full_export_canonical_parent',j['canonical_parent']);cp=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cp;spec.loader.exec_module(cp)
        pred,meta=cp.build_parent(np.arange(len(x)),np.arange(len(x),len(x)+len(q)),data_dir=bank,return_metadata=True)
        models=bank/'canonical_fits'/meta['identity'][:24]/'models'
        import pandas as pd
        runtime=cp.load_file('_canonical_t2_runtime',cp.source_contract()[0]/'runtime.py');frame=pd.DataFrame(q,columns=names.tolist());frame.insert(0,'sample_id',qids)
        replay,parts=runtime.predict_frame(frame,models=models,return_parts=True)
        if not np.array_equal(pred,replay):raise ValueError('Cold model inference does not replay')
        functions=np.c_[parts['v20y'][:,1],parts['mdv2_raw'][:,1],parts['expert_times'].T]
        jac,drift=derive(models,cp.source_contract()[0],q,names,functions[:,2:].T)
        np.savez_compressed(out/'prediction.npz',prediction=pred,functions=functions,sensitivity=jac,query_ids=qids,fit_ids=ids)
        write(out/'RESULT.json',dict(id=j['id'],status='completed',fit_rows=len(x),query_rows=len(q),data_sha256=j['data_sha256'],metadata=meta,
            models=str(models),prediction_sha256=sha(out/'prediction.npz'),query_targets_present=False,exact_model_replay=True,
            jacobian_forward_drift=drift,network_blocked=True,elapsed_seconds=time.monotonic()-start))
        print(j['id']+' completed; actual FIT rows '+str(len(x)),flush=True)
    except Exception:write(out/'FAILED.json',dict(id=j['id'],traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
