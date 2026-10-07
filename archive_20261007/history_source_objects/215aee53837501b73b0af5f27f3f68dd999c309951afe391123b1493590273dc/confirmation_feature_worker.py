"""Precompute canonical parent inputs; never score confirmation labels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,socket
import numpy as np,pandas as pd
import canonical_parent as cp

def main(path):
    job=json.loads(Path(path).read_text('utf-8'));root=Path(job['root'])
    for n,h in job['source_files'].items():assert cp.digest(Path(job['source_dir'])/n)==h
    def block(*a,**k):raise RuntimeError('Network forbidden')
    socket.socket.connect=block;socket.socket.connect_ex=block;socket.create_connection=block
    x,_,ids,names,protocol=cp.base.load_dataset(root/'data')
    tr,va=cp.base.get_split(protocol,'confirmation',allow_confirmation=True)
    pred,meta=cp.build_parent(tr,va,data_dir=root/'data',return_metadata=True)
    runtime=cp.load_file('_canonical_t2_runtime',Path(job['source_dir'])/'canonical_source/runtime.py')
    _,_,dist=runtime.load_sources()
    frame=pd.DataFrame(x[va],columns=names.tolist());frame.insert(0,'sample_id',ids[va])
    models=root/'data/canonical_fits'/meta['identity'][:24]/'models'
    p,parts=runtime.predict_frame(frame,models=models,return_parts=True)
    assert np.array_equal(p,pred)
    upstream=runtime.expert_predict(models/'upstream_expert_260927.pt',frame,dist)
    bank=np.column_stack([parts['v20y'][:,1],parts['mdv2_time'],parts['expert_times'].T,upstream])
    out=root/'artifacts'/job['job_id'];out.mkdir(parents=True,exist_ok=True)
    target=out/'confirmation_parent_features.npz'
    np.savez_compressed(target,train_idx=tr,valid_idx=va,parent=pred,bank=bank)
    report={'status':'completed','job_id':job['job_id'],'role':'confirmation_features_only_not_scored',
        'parent_recipe_hash':cp.recipe_hash(cp.KIND,protocol),'parent_fit':meta,
        'features_path':str(target),'features_sha256':cp.digest(target),'query_labels_used':False,
        'confirmation_metric_computed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
    (out/'DONE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);main(p.parse_args().job)
