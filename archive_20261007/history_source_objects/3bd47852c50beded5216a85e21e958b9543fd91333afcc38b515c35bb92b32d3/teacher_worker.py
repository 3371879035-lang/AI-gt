"""Cold T2 fits with query targets physically absent from each worker input."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,sys,time,traceback,importlib.util
import numpy as np
from common import read,write,sha,block_network,disjoint

def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Immutable teacher job already terminal')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    started=time.monotonic()
    try:
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Frozen teacher pipeline changed')
        for p,h in j['source_contract'].items():
            if sha(p)!=h:raise ValueError('Teacher source changed')
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Teacher input changed')
        block_network()
        with np.load(j['data'],allow_pickle=False) as z:
            if set(z.files)!={'fit_x','fit_y','fit_ids','query_x','query_ids','names'}:raise ValueError('Teacher has forbidden fields')
            x,y,ids,q,qids,names=[z[k].copy() for k in ('fit_x','fit_y','fit_ids','query_x','query_ids','names')]
        disjoint(ids,qids)
        if y.shape!=(len(x),2) or not np.isfinite(y).all():raise ValueError('Teacher training labels')
        bank=out/'restricted_bank';bank.mkdir(exist_ok=True)
        # The canonical API uses one table. Query labels are NaN placeholders,
        # never the true targets and never part of the supplied training indices.
        np.savez_compressed(bank/'dataset.npz',X=np.r_[x,q],y=np.r_[y,np.full((len(q),2),np.nan)],
                            ids=np.r_[ids,qids],names=names)
        write(bank/'protocol.json',{'dataset_sha256':sha(bank/'dataset.npz'),'feature_names':names.tolist(),
            'query_labels_physically_absent':True,'official_source_hashes':j['official_source_hashes']})
        source=Path(j['canonical_parent']);spec=importlib.util.spec_from_file_location('_task_canonical_parent',source)
        cp=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cp;spec.loader.exec_module(cp)
        tr=np.arange(len(x));va=np.arange(len(x),len(x)+len(q))
        pred,meta=cp.build_parent(tr,va,data_dir=bank,return_metadata=True)
        fitdir=bank/'canonical_fits'/meta['identity'][:24]
        import pandas as pd
        runtime=cp.load_file('_canonical_t2_runtime',cp.source_contract()[0]/'runtime.py')
        frame=pd.DataFrame(q,columns=names.tolist());frame.insert(0,'sample_id',qids)
        replay,parts=runtime.predict_frame(frame,models=fitdir/'models',return_parts=True)
        if not np.array_equal(pred,replay):raise ValueError('Teacher save/load mismatch')
        # Expert contrasts retain eight distinct historical functions. Iron and
        # actual_baseline remain available as teacher context, never true labels.
        functions=np.c_[parts['v20y'][:,1],parts['mdv2_raw'][:,1],parts['expert_times'].T]
        np.savez_compressed(out/'prediction.npz',prediction=pred,functions=functions,query_ids=qids,fit_ids=ids)
        write(out/'RESULT.json',{'id':j['id'],'status':'completed','mode':'teacher','fit_rows':len(x),'query_rows':len(q),
            'data_sha256':j['data_sha256'],'source_contract':j['source_contract'],'metadata':meta,
            'prediction_sha256':sha(out/'prediction.npz'),'query_targets_present':False,'fitted_full_data_teacher_loaded':False,
            'network_blocked':True,'exact_model_replay':True,'elapsed_seconds':time.monotonic()-started})
        print(j['id']+' teacher completed',flush=True)
    except Exception:write(out/'FAILED.json',{'id':j['id'],'traceback':traceback.format_exc()});raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
