"""Fresh, query-label-blind saved response inference and independent equations."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,json,pickle,sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def require(v,m):
    if not v:raise ValueError(m)

def run(job_path,output_path):
    j=read(job_path);require(not any('truth' in k or 'selection' in k for k in j),'Blind audit job only')
    snap=Path(j['snapshot']).resolve();sys.path.insert(0,str(snap))
    from resource_gate import identity
    from adapter import tree_hash
    from model import state_hash
    from response import FrozenGeometryResponse,load_original_kernel
    from worker import keys,predict
    for n,h in j['sources'].items():require(sha(snap/n)==h,'Frozen source '+n)
    require(sha(j['data'])==j['data_sha256'],'Blind data hash')
    z=dict(np.load(j['data'],allow_pickle=False));require(set(z)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Five key physical schema')
    require(not(set(z['fit_ids'])&set(z['query_ids'])),'FIT/query IDs disjoint')
    require(np.isnan(z['query_x'][:,23]).all(),'Timeparent absent')
    out=Path(j['out']);r=read(out/'RESULT.json')
    require(r['sources']==j['sources'] and r['data_sha256']==j['data_sha256'],'Result binding')
    require(sha(r['base_encoder_path'])==r['base_encoder_sha256']==j['geometry']['model_sha256'],'Saved selected encoder hash')
    require(sha(r['response_path'])==r['response_sha256'],'Saved response hash')
    m=pickle.loads(Path(r['base_encoder_path']).read_bytes());head=FrozenGeometryResponse.load(r['response_path'])
    order=np.argsort(z['fit_ids'],kind='stable')
    require(np.array_equal(m.memory_ids,z['fit_ids'][order]),'FIT memory IDs')
    require(np.array_equal(m.memory_x,z['fit_x'][order],equal_nan=True) and np.array_equal(m.memory_y,z['fit_y'][order]),'Same actual FIT memory')
    before={'parameter':state_hash(m.net.state_dict()),'keycache':tree_hash(m.key_cache),'memory':tree_hash((m.memory_x,m.memory_y,m.memory_ids,m.memory_target,m.unit)),'preprocessing':m.pre.digest(),'response':head.digest(),'torch_rng':tree_hash(torch.get_rng_state())}
    require(before['parameter']==j['geometry']['parameter_sha256']==r['base_parameter_sha256_before'],'Selected parameter')
    require(before['keycache']==r['key_cache_sha256_before'] and before['response']==r['FIT_memory_digest'],'Selected fixed cache and response memory')
    with threadpool_limits(1):
        pred,diag=predict(m,head,z['query_x'],z['query_ids'])
        records=[]
        for mode,p in pred.items():
            saved=np.load(r['predictions'][mode]['path'],allow_pickle=False)
            require(sha(r['predictions'][mode]['path'])==r['predictions'][mode]['sha256'],'Prediction hash '+mode)
            require(np.array_equal(saved['query_ids'],z['query_ids']) and np.array_equal(saved['prediction'],p),'Fresh saved forward byteexact '+mode)
            require(np.array_equal(p[:,0],z['query_x'][:,22]),'OldIron exact '+mode)
            records.append({'mode':mode,'rows':len(p),'byteexact_saved_prediction':True,'old_Iron_exact':True})
        # Independent explicit query-centered 65D normal equations, not the
        # centered covariance implementation used by the response object.
        qkeys=keys(m,z['query_x'][:64]);q=qkeys[:3]
        kernel=load_original_kernel();_,weights=kernel.literal_kernel(q,head.support_keys,head.support_values,T=2.)
        zkey=head.support_keys.double().numpy();target=head.support_values.double().numpy()
        independent=[]
        predicted,_=head.predict_heldout(q,z['query_ids'][:3],mode='local_linear')
        for i,(query,weight) in enumerate(zip(q.double().numpy(),weights.numpy())):
            design=np.column_stack((np.ones(len(zkey)),zkey-query))
            penalty=np.diag(np.r_[0.,np.full(64,.1)])
            lhs=design.T@(weight[:,None]*design)+penalty
            rhs=design.T@(weight[:,None]*target)
            theta=np.linalg.solve(lhs,rhs)
            residual=design@theta-target
            grad=design.T@(weight[:,None]*residual)+penalty@theta
            maxgrad=float(np.max(np.abs(grad)))
            value_error=float(abs(theta[0,0]-predicted[i,0].item()))
            require(value_error<=1e-9*(1+abs(theta[0,0])),'Independent V11 query-centered value')
            require(maxgrad<=1e-9*(1+float(np.max(np.abs(rhs)))),'Independent normal equation stationarity')
            independent.append({'query_position':i,'dimension':65,'slope_ridge':.1,'intercept_penalized':False,'value_absolute_error':value_error,'stationarity_maxabs':maxgrad,'query_truth_read':False})
    after={'parameter':state_hash(m.net.state_dict()),'keycache':tree_hash(m.key_cache),'memory':tree_hash((m.memory_x,m.memory_y,m.memory_ids,m.memory_target,m.unit)),'preprocessing':m.pre.digest(),'response':head.digest(),'torch_rng':tree_hash(torch.get_rng_state())}
    require(before==after,'Forward does not change selected encoder/cache/FIT memory/RNG')
    record={'passed':True,'fold':j['fold'],'encoder_step':j['geometry']['encoder_step'],'identity':identity(),'audit_source_sha256':sha(__file__),'job_sha256':sha(job_path),'RESULT_sha256':sha(out/'RESULT.json'),'source_hashes':j['sources'],'fresh_forward':records,'independent_query_normal_equations':independent,'frozen_state_before':before,'frozen_state_after':after,'optimizer_updates':0,'query_truth_read':False,'outer_or_original689_read':False,'saved_inference_only':True}
    Path(output_path).write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'passed':True,'fold':j['fold'],'modes_exact':2,'independent_queries':3},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.job,a.output)
