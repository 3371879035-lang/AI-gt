"""Batch artifact/control gate opens all own-inner labels only after three jobs."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from resource_gate import read,save
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(v,msg):
    if not v:raise ValueError(msg)
def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0);return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()),iron_score=float(100*(1-w[0])),time_score=float(100*(1-w[1])))
def validate_controls(controls,fold,ids):
    require(set(controls)=={'T2','forest_time','forest_dual','C063'},'Four actual own-inner controls required');checked={}
    for name,c in controls.items():
        require(sha(c['result'])==c['result_sha256'] and sha(c['prediction'])==c['prediction_sha256'],'Actual control artifact '+name)
        r=read(c['result']);require(r['stage']=='inner' and r['fold']==fold,'Actual control fold '+name)
        source_session=read(c['source_session']);require(sha(c['source_session'])==c['source_SESSION_sha256'],'Frozen control source SESSION')
        sources=r['source_hashes'] if name=='C063' else r['sources'];require(sources==source_session['sources'],'Actual control source dictionary')
        for n,h in sources.items():require(sha(Path(source_session['snapshot'])/n)==h,'Actual control source '+n)
        for k,hk in [('curves','curves_sha256'),('model','model_sha256'),('model_joblib','model_joblib_sha256')]:
            if k in c:require(sha(c[k])==c[hk],'Actual control model/curve '+name)
        p=np.load(c['prediction'],allow_pickle=False);allowed=[{'prediction','query_ids'}]
        if name=='C063':allowed.append({'prediction','query_ids','parent'})
        require(set(p.files) in allowed and np.array_equal(p['query_ids'],ids),'Actual control ID/schema '+name)
        pred=p['prediction'];require(pred.shape==(len(ids),2) and np.isfinite(pred).all() and (pred>0).all(),'Finite control predictions')
        checked[name]=dict(prediction=pred,reference=c)
    return checked
def validate_batch(session):
    s=session;require(s['scope']=='own_inner_only_fixed_geometry_response_diagnostic' and set(s['plans'])=={'dev0','dev1','dev2'},'Exactly three fixed own-inner worlds')
    for n,h in s['sources'].items():require(sha(Path(s['snapshot'])/n)==h,'Frozen diagnostic source '+n)
    results={};records=[]
    for fold,plan in s['plans'].items():
        j=read(plan['job']);require(sha(plan['job'])==plan['job_sha256'] and j['sources']==s['sources'] and not any('truth' in k or 'selection' in k for k in j),'Frozen blind job')
        out=Path(j['out']);require((out/'RESULT.json').exists() and not(out/'FAILED.json').exists(),'All three jobs completed before any metric truth')
        r=read(out/'RESULT.json');require(r['sources']==s['sources'] and r['geometry']==j['geometry'] and r['data_sha256']==j['data_sha256'] and r['fold']==fold,'Frozen response source/data/geometry')
        require(not r['query_labels_in_worker'] and not r['query_labels_in_optimizer'] and r['worker_has_no_metric_reward'] and r['encoder_optimizer_updates']==r['response_optimizer_updates']==0,'Fixed response no query-label update')
        require(r['base_parameter_sha256_before']==r['base_parameter_sha256_after']==j['geometry']['parameter_sha256'] and r['key_cache_sha256_before']==r['key_cache_sha256_after'],'Frozen actual parameter/cache state')
        require(r['saved_head_fresh_load_exact'] and r['old_Iron_exact'] and r['constant_actual_prediction_byteexact'],'Saved inference and oldIron gate')
        for k,h in [('response_path','response_sha256'),('base_encoder_path','base_encoder_sha256')]:require(sha(r[k])==r[h],'Saved private decoder/encoder artifact')
        require(r['base_encoder_sha256']==j['geometry']['model_sha256'],'Saved encoder copied exact actual source')
        for n,k in [('FIT_DIAGNOSTICS.json','FIT_DIAGNOSTICS_sha256'),('QUERY_DIAGNOSTICS.json','QUERY_DIAGNOSTICS_sha256')]:require(sha(out/n)==r[k],'Actual response diagnostic')
        require(sha(j['data'])==j['data_sha256'],'Blind response input');z=np.load(j['data'],allow_pickle=False)
        require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(z['fit_ids'])&set(z['query_ids'])),'Physical role schema')
        require(np.isnan(z['query_x'][:,23]).all() and np.isnan(z['fit_x'][:,23]).all(),'Physical absent parent-Time slot')
        predictions={}
        for mode in ('constant','local_linear'):
            p=r['predictions'][mode];require(sha(p['path'])==p['sha256'],'Saved response prediction');v=np.load(p['path'],allow_pickle=False)
            require(set(v.files)=={'prediction','query_ids'} and np.array_equal(v['query_ids'],z['query_ids']),'Actual query IDs')
            pred=v['prediction'];require(pred.shape==(len(z['query_ids']),2) and np.isfinite(pred).all() and (pred>0).all(),'Finite two-target response')
            require(np.array_equal(pred[:,0],z['query_x'][:,22]),'Frozen oldIron exact');predictions[mode]=pred
        require(sha(j['geometry']['prediction'])==j['geometry']['prediction_sha256'],'Actual constant reference');old=np.load(j['geometry']['prediction'],allow_pickle=False)
        require(np.array_equal(old['prediction'],predictions['constant']) and np.array_equal(old['query_ids'],z['query_ids']),'Constant byte exact actual prior prediction')
        controls=validate_controls(plan['controls'],fold,z['query_ids']);results[fold]=dict(predictions=predictions,query_ids=z['query_ids'].copy(),controls=controls,worker_result=r)
        records.append(dict(fold=fold,RESULT_sha256=sha(out/'RESULT.json'),job_sha256=plan['job_sha256'],data_sha256=j['data_sha256'],geometry_source_RESULT_sha256=j['geometry']['source_RESULT_sha256'],response_sha256=r['response_sha256'],base_parameter_sha256=r['base_parameter_sha256_after'],cache_sha256=r['key_cache_sha256_after'],prediction_hashes={m:r['predictions'][m]['sha256'] for m in predictions},actual_controls={n:dict(RESULT_sha256=c['reference']['result_sha256'],prediction_sha256=c['reference']['prediction_sha256'],IDs_exact=True,sources_exact=True) for n,c in controls.items()}))
    return results,dict(passed=True,scope='all_three_fixed_responses_and12_actual_controls_before_truth',all_three_complete=True,source_hashes=s['sources'],records=records,query_or_outer_truth_opened=False,optimizer_updates=0)
def run(session_path):
    s=read(session_path);root=Path(s['run_dir']);require(not(root/'METRIC_REVIEW.json').exists(),'Never repeat a completed diagnostic metric batch')
    results,gate=validate_batch(s);gate['SESSION_sha256']=sha(session_path);save(root/'BATCH_PRE_METRIC_GATE.json',gate)
    rows=[]
    for fold,plan in s['plans'].items():
        v=results[fold];require(sha(plan['metric_truth'])==plan['metric_truth_sha256'],'Separate own-inner labels hash')
        truth=np.load(plan['metric_truth'],allow_pickle=False);require(set(truth.files)=={'y','query_ids'} and np.array_equal(truth['query_ids'],v['query_ids']),'Metric-only actual target roles')
        y=truth['y'];require(y.shape==v['predictions']['constant'].shape and np.isfinite(y).all() and (y>0).all(),'Positive official own-inner targets')
        control={n:metric(y,c['prediction']) for n,c in v['controls'].items()};strong=max(control,key=lambda n:control[n]['score'])
        modes={m:dict(metrics=metric(y,p),delta_vs_constant=metric(y,p)['score']-metric(y,v['predictions']['constant'])['score'],delta_vs_each_control={n:metric(y,p)['score']-c['score'] for n,c in control.items()}) for m,p in v['predictions'].items()}
        rows.append(dict(fold=fold,encoder_step=v['worker_result']['encoder_step'],modes=modes,actual_controls=control,strong_kind=strong,decoder_or_geometry_selection_performed=False))
    result=dict(scope='own_inner_only_fixed_geometry_response_diagnostic',passed=True,rows=rows,BATCH_PRE_METRIC_GATE_sha256=sha(root/'BATCH_PRE_METRIC_GATE.json'),SESSION_sha256=sha(session_path),source_hashes=s['sources'],all_three_artifacts_and12_controls_gated_before_truth=True,no_new_DreamRSI_policy=True,new_algorithm_claim=False,geometry_and_ridge_never_changed_by_metric=True,outer_or_official_or_original689_used=False,model_or_optimizer_updated=False,development_folds_reused=True)
    save(root/'METRIC_REVIEW.json',result);print(json.dumps(dict(passed=True,folds=3),ensure_ascii=False));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--session',required=True);run(p.parse_args().session)
