"""Portable offline model inference; no training file or cached query predictions."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,importlib.util,pickle,sys,time,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from evidence import read,write,sha,block_network
from sensitivity import derive
torch.set_num_threads(1)
# Enforce the same BLAS arithmetic even when called from a process which
# imported NumPy before this module set its environment variables.
_POOL_LIMIT=threadpool_limits(limits=1)
def verify_manifest(package):
    m=read(package/'MODEL_MANIFEST.json')
    for n,h in m['files'].items():
        if sha(package/n)!=h:raise ValueError('Model package integrity mismatch: '+n)
    return m
def load_runtime(package):
    p=package/'source/t2/canonical_source/runtime.py'
    spec=importlib.util.spec_from_file_location('_full_deployment_runtime',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m
def input_frame(samples,features,feature_names):
    a=pd.read_csv(samples);b=pd.read_csv(features)
    if set(a.columns)!={'sample_id','spout_no'} or set(b.columns)!=set(feature_names)-{'spout_no'}|{'sample_id'}:raise ValueError('Only official unlabeled sample/features schema accepted')
    if not a.sample_id.is_unique or not b.sample_id.is_unique or set(a.sample_id)!=set(b.sample_id):raise ValueError('Test identity mismatch')
    d=a.merge(b,on='sample_id',sort=False,validate='one_to_one')
    if d.sample_id.tolist()!=a.sample_id.tolist() or not np.isfinite(d[feature_names].to_numpy(float)).all():raise ValueError('Invalid test feature/order')
    return d
def predict_all(package,frame,only=None):
    package=Path(package).resolve();verify_manifest(package);block_network();runtime=load_runtime(package)
    if any(n in frame.columns for n in ('tap_iron','tap_time_len','pred_tap_iron','pred_tap_time_len')):raise ValueError('Prediction input contains target fields')
    if set(frame.columns)!=set(['sample_id']+runtime.FEATURES):raise ValueError('Unknown inference field')
    base,parts=runtime.predict_frame(frame,models=package/'models/t2',return_parts=True)
    functions=np.c_[parts['v20y'][:,1],parts['mdv2_raw'][:,1],parts['expert_times'].T];x=frame[runtime.FEATURES].to_numpy(float);ids=frame.sample_id.to_numpy(str)
    sys.path.insert(0,str(package/'source/adapters'))
    from bounded_geometry import configure
    configure();recipes=read(package/'FROZEN_RECIPES.json');results={};jac=None
    for c in recipes['candidates']:
        if only and c['id']!=only:continue
        if c['id'].startswith('04_') and jac is None:jac,_=derive(package/'models/t2',package/'source/t2/canonical_source',x,runtime.FEATURES,functions[:,2:].T)
        members=[]
        for h in c['heads']:
            p=package/'models'/c['id']/(h['origin_fold']+'.pkl')
            with p.open('rb') as f:model=pickle.load(f)
            graph=getattr(model,'hypothesis',getattr(model,'graph',{}))
            if len(model.ids)!=2754 or model.mix!=h['mix'] or graph!=h['graph']:raise ValueError('Frozen full-model recipe mismatch')
            args=(x,base[:,1],functions,ids)
            if c['id'].startswith('04_'):args=args+(jac,)
            members.append(model.predict(*args))
        time_pred=sum(w*a for w,a in zip(recipes['head_weights'],members))
        pred=np.c_[base[:,0],time_pred]
        if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Nonpositive/nonfinite prediction')
        results[c['id']]=pred
    if only and only not in results:raise ValueError('Unknown candidate')
    return results,base
def export(package,frame,out,only=None):
    start=time.monotonic();results,base=predict_all(package,frame,only);runtime=sys.modules['_full_deployment_runtime'];out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for cid,pred in results.items():
        folder=out/cid;csv=folder/'result.csv';digest=runtime.write_result(csv,frame.sample_id,pred)
        path=folder/'求放过_bf_tap_predict_round2.zip'
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:z.write(csv,'result.csv')
        rows.append(dict(id=cid,rows=len(pred),csv_sha256=digest,zip_sha256=sha(path),csv=str(csv.resolve()),submission_zip=str(path.resolve()),
            time_delta_mean_vs_full_T2=float(np.mean(pred[:,1]-base[:,1])),time_delta_abs_mean_vs_full_T2=float(np.mean(np.abs(pred[:,1]-base[:,1]))),time_delta_abs_max_vs_full_T2=float(np.max(np.abs(pred[:,1]-base[:,1]))),official_score=None))
    report=dict(candidates=rows,inference_seconds=time.monotonic()-start,only_saved_models_used=True,test_targets_used=False,network_blocked=True,
        cached_query_predictions_used=False,experimental_full_refit_exports=True,guaranteed_improvement=False)
    write(out/'EXPORT_REPORT.json',report);print(__import__('json').dumps(report,ensure_ascii=False,indent=2),flush=True);return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--samples',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--candidate');a=p.parse_args()
    runtime=load_runtime(a.package);export(a.package,input_frame(a.samples,a.features,runtime.FEATURES),a.out,a.candidate)
