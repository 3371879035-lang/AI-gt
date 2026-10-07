"""One fixed, query-label-blind response pair; no encoder/optimizer updates."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,json,pickle,shutil,time,traceback
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from resource_gate import identity,read,save
from common import offline,metric
from model import state_hash
from adapter import tree_hash
from response import FrozenGeometryResponse,load_original_kernel

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(v,msg):
    if not v:raise ValueError(msg)
def digest_array(v):
    a=np.asarray(v);return hashlib.sha256(str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes()).hexdigest()
def source_gate(job):
    require(not any('truth' in k or 'selection' in k for k in job),'Worker packet cannot name query truth/selection')
    for n,h in job['sources'].items():require(sha(Path(job['snapshot'])/n)==h,'New frozen source '+n)
    require(sha(job['data'])==job['data_sha256'],'Actual blind five-key packet hash')
    g=job['geometry'];r=read(g['source_result']);require(sha(g['source_result'])==g['source_RESULT_sha256'],'Actual fixed geometry RESULT')
    require(r['sources']==g['source_hashes'] and r['config']==g['config'] and r['completed_steps']==g['encoder_step'],'Actual fixed graph/step/source binding')
    require(r['stage']=='inner' and r['fold']==job['fold'] and r['config']['origin']=='absolute_time' and r['config']['risk']=='rnc','Only declared same-fold raw-Time RNC geometry')
    require(r['data_sha256']==job['data_sha256']==g['data_sha256'],'Actual same-FIT packet')
    for n,h in g['source_hashes'].items():require(sha(Path(g['source_snapshot'])/n)==h,'Historical frozen geometry source '+n)
    for key,hkey in [('model','model_sha256'),('checkpoint','checkpoint_sha256'),('prediction','prediction_sha256')]:
        require(sha(g[key])==g[hkey]==r[hkey],'Geometry artifact '+key)
    return r
def keys(model,x,chunk=64):
    z,cat=model.pre.transform(x);model.net.eval()
    with torch.no_grad():return torch.cat([model.net.encode(z[i:i+chunk],cat[i:i+chunk]) for i in range(0,len(x),chunk)]).detach()
def predict(model,head,x,ids,fit=False):
    if fit:
        qkeys=head.support_keys;chunk=min(64,max(1,len(ids)//3))
    else:qkeys=keys(model,x);chunk=64
    result={};diags={}
    for mode in ('constant','local_linear'):
        values=[];rows=[]
        for i in range(0,len(x),chunk):
            if fit:v,d=head.predict_fit_chunk(qkeys[i:i+chunk],ids[i:i+chunk],mode)
            else:v,d=head.predict_heldout(qkeys[i:i+chunk],ids[i:i+chunk],mode)
            values.append(v.numpy());rows.append(dict(rows=len(v),**d))
        value=np.concatenate(values);result[mode]=model.decode(x,value);diags[mode]=rows
        require(np.array_equal(result[mode][:,0],x[:,22]),'Frozen oldIron byte exact')
    return result,diags
def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    require(not(out/'RESULT.json').exists() and not(out/'FAILED.json').exists(),'Never repeat an actual response job')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    save(out/'WORKER_DRIVER.json',identity());beg=time.monotonic()
    try:
        original=source_gate(j);offline();data=dict(np.load(j['data'],allow_pickle=False))
        require(set(data)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical five-key schema')
        require(not(set(data['fit_ids'])&set(data['query_ids'])),'Actual FIT/query roles disjoint')
        for name in ('fit_x','query_x'):
            require(data[name].shape[1]==24 and np.isfinite(data[name][:,:23]).all() and np.isnan(data[name][:,23]).all(),'Raw-Time parent slot physically absent; oldIron legal')
        with threadpool_limits(1):
            import adapter
            require(Path(adapter.__file__).resolve()==(Path(j['snapshot'])/'adapter.py').resolve(),'Canonical pickle module is source-bound local snapshot')
            model=pickle.loads(Path(j['geometry']['model']).read_bytes());order=np.argsort(data['fit_ids'],kind='stable')
            require(model.config==j['geometry']['config'] and model.completed_steps==j['geometry']['encoder_step'],'Saved fixed encoder config/step')
            require(np.array_equal(model.fit_ids,data['fit_ids']) and np.array_equal(model.query_ids,data['query_ids']),'Saved encoder actual role IDs')
            require(np.array_equal(model.memory_ids,data['fit_ids'][order]) and np.array_equal(model.memory_x,data['fit_x'][order],equal_nan=True) and np.array_equal(model.memory_y,data['fit_y'][order]),'Lawful same-FIT memory')
            before=state_hash(model.net.state_dict());require(before==original['latest_parameter_sha256']==j['geometry']['parameter_sha256'],'Frozen trained parameters')
            require(model.pre.digest()==original['preprocessing_sha256'],'Frozen FIT preprocessing')
            require(model.key_cache is not None and model.key_cache_parameter_sha256==before,'Actual saved FIT key cache')
            cache_sha=tree_hash(model.key_cache);fresh=keys(model,model.memory_x,128)
            require(torch.equal(fresh,model.key_cache),'Frozen saved FIT cache rebuild exact')
            binding=dict(source_RESULT_sha256=j['geometry']['source_RESULT_sha256'],checkpoint_sha256=j['geometry']['checkpoint_sha256'],model_sha256=j['geometry']['model_sha256'],data_sha256=j['data_sha256'],fold=j['fold'],encoder_step=j['geometry']['encoder_step'],source_hashes=j['sources'],target_space='normalized_absolute_Time',unit_sha256=digest_array(model.unit))
            head=FrozenGeometryResponse(model.key_cache,model.memory_target,model.memory_ids,binding)
            kernel=load_original_kernel()
            require(Path(kernel.__file__).resolve()==(Path(j['snapshot'])/'model.py').resolve() and sha(kernel.__file__)==j['sources']['model.py'],'Self-contained exact copied original kernel')
            qp,query_diag=predict(model,head,data['query_x'],data['query_ids'])
            old=np.load(j['geometry']['prediction'],allow_pickle=False)
            require(set(old.files)=={'prediction','query_ids'} and np.array_equal(old['query_ids'],data['query_ids']) and np.array_equal(qp['constant'],old['prediction']),'Constant pair byte exact to actual selected geometry prediction')
            fp,fit_diag=predict(model,head,model.memory_x,model.memory_ids,True)
            fit_records={mode:dict(metrics=metric(model.memory_y,p),chunks=fit_diag[mode],floor_fraction=float(np.mean(p<=1e-6)),whole_FIT_query_chunk_excluded=True,not_independent_validation=True) for mode,p in fp.items()}
            headpath=out/'response.pt';head.save(headpath);base=out/'base_encoder.pkl';shutil.copyfile(j['geometry']['model'],base)
            restored_model=pickle.loads(base.read_bytes());restored_head=FrozenGeometryResponse.load(headpath);fresh_pred,_=predict(restored_model,restored_head,data['query_x'],data['query_ids'])
            require(all(np.array_equal(qp[mode],fresh_pred[mode]) for mode in qp),'Fresh object saved head and encoder inference byte exact')
            require(state_hash(model.net.state_dict())==before and tree_hash(model.key_cache)==cache_sha and head.digest()==head.frozen_digest,'No encoder/cache/FIT-response mutation')
            predictions={}
            for mode,p in qp.items():
                pp=out/(mode+'_prediction.npz');np.savez_compressed(pp,prediction=p,query_ids=data['query_ids']);predictions[mode]=dict(path=str(pp),sha256=sha(pp))
            save(out/'FIT_DIAGNOSTICS.json',fit_records);save(out/'QUERY_DIAGNOSTICS.json',dict(chunks=query_diag,query_labels_read=False))
        save(out/'RESULT.json',dict(id=j['id'],fold=j['fold'],stage='inner',scope='fixed_geometry_response_diagnostic',sources=j['sources'],data_sha256=j['data_sha256'],geometry=j['geometry'],encoder_step=j['geometry']['encoder_step'],base_parameter_sha256_before=before,base_parameter_sha256_after=before,key_cache_sha256_before=cache_sha,key_cache_sha256_after=cache_sha,preprocessing_sha256=original['preprocessing_sha256'],unit_sha256=binding['unit_sha256'],response_path=str(headpath),response_sha256=sha(headpath),base_encoder_path=str(base),base_encoder_sha256=sha(base),FIT_memory_digest=head.frozen_digest,predictions=predictions,FIT_DIAGNOSTICS_sha256=sha(out/'FIT_DIAGNOSTICS.json'),QUERY_DIAGNOSTICS_sha256=sha(out/'QUERY_DIAGNOSTICS.json'),fit_rows=len(data['fit_x']),query_rows=len(data['query_x']),old_Iron_exact=True,parent_Time_physically_absent=True,constant_actual_prediction_byteexact=True,saved_head_fresh_load_exact=True,encoder_optimizer_updates=0,response_optimizer_updates=0,query_labels_in_worker=False,query_labels_in_optimizer=False,worker_has_no_metric_reward=True,CPU_only=True,worker_threads=1,elapsed_seconds=time.monotonic()-beg))
        print(j['id']+' response pair complete',flush=True)
    except Exception:save(out/'FAILED.json',dict(id=j['id'],traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
