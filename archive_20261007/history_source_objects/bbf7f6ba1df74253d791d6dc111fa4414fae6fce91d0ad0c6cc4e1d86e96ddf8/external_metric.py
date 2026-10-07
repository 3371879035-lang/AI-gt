"""Own-inner labels are opened only by this independent metric interpreter."""
from pathlib import Path
import argparse,hashlib,json,os
import numpy as np
from policy import paired_band

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def save(p,v):
    p=Path(p);t=p.with_name(p.name+'.metric.partial');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()),iron_score=float(100*(1-w[0])),time_score=float(100*(1-w[1])))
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
def run(packet):
    p=read(packet);require(p['scope']=='own_inner_only_external_metric','No outer metric support')
    job=read(p['job']);require(job['stage']=='inner' and not any('truth' in k or 'selection' in k for k in job),'Physical worker schema')
    out=Path(job['out']);r=read(out/'RESULT.json')
    require(r['sources']==job['sources'] and r['data_sha256']==job['data_sha256'] and r['config']==job['config'],'Actual source/data/graph binding')
    require(r['seed']==job['seed'] and r['fold']==job['fold'] and r['completed_steps']==job['target_steps'],'Actual completed seed/fold/rung')
    require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'] and r['external_checkpoint_selection'],'Worker truth flags')
    require(r.get('prediction_branch')=='fixed_disjoint_role_swap_average' and r.get('self_branch_used_for_reward') is False,'Only fixed disjoint-role swap average earns reward')
    require(not any(k in r for k in ('metrics','inner_score','selection_y')),'No worker own-inner scoring')
    for source,h in r['sources'].items():require(sha(Path(job['snapshot'])/source)==h,'Actual frozen worker source '+source)
    for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:require(sha(out/name)==r[key],'Actual artifact '+name)
    require(sha(job['data'])==job['data_sha256'],'Actual blind input identity')
    blind=np.load(job['data'],allow_pickle=False)
    require(set(blind.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(blind['fit_ids'])&set(blind['query_ids'])),'Physical five-key disjoint roles')
    origin=job['config']['origin']
    for key in ('fit_x','query_x'):
        if origin=='absolute_time':require(np.isnan(blind[key][:,23]).all() and np.isfinite(blind[key][:,22]).all(),'Independent absolute-Time physical parent-Time absence')
        elif origin=='dual':require(np.isnan(blind[key][:,22:24]).all(),'Independent dual physical parent absence')
        else:require(origin=='time' and np.isfinite(blind[key][:,22:24]).all(),'Lawful residual Time parent slots')
    pred=np.load(out/'prediction.npz',allow_pickle=False)
    require(set(pred.files)=={'prediction','prediction_self','query_ids'} and np.array_equal(pred['query_ids'],blind['query_ids']),'Saved prediction actual IDs')
    prediction=pred['prediction'];require(prediction.shape==(len(pred['query_ids']),2) and np.isfinite(prediction).all() and (prediction>0).all(),'Finite positive two-target outputs')
    if origin!='dual':require(np.array_equal(prediction[:,0],blind['query_x'][:,22]),'Frozen oldIron exact')
    self_prediction=pred['prediction_self'];require(self_prediction.shape==prediction.shape and np.isfinite(self_prediction).all() and (self_prediction>0).all() and np.array_equal(self_prediction[:,0],blind['query_x'][:,22]),'Fixed self-control shape/oldIron')
    require(r['per_encoder_steps']==r['completed_steps'] and r['total_encoder_optimizer_updates']==2*r['completed_steps'],'Pair counter consistency')
    controls=validate_controls(p['controls'],job['fold'],pred['query_ids'])
    # All blind artifacts and actual controls pass their gate before labels open.
    require(sha(p['truth'])==p['truth_sha256'],'Separate own-inner metric packet hash')
    truth=np.load(p['truth'],allow_pickle=False);require(set(truth.files)=={'y','query_ids'} and np.array_equal(truth['query_ids'],pred['query_ids']),'Separate metric-only label roles')
    y=truth['y'];require(y.shape==prediction.shape and np.isfinite(y).all() and (y>0).all(),'Metric positive official own-inner targets')
    loss=np.abs(y-prediction)/y.mean(0);comparisons=[];control_losses={}
    for name,v in controls.items():
        cp=v['prediction'];c=v['reference'];cm=metric(y,cp);cl=np.abs(y-cp)/y.mean(0);control_losses[name]=cl
        comparisons.append(dict(kind=name,metrics=cm,candidate_combined_delta=metric(y,prediction)['score']-cm['score'],
            actual_same_fold_prediction_sha256=c['prediction_sha256'],actual_source_RESULT_sha256=c['result_sha256'],
            actual_frozen_sources_exact=True,actual_IDs_exact=True,conditional_paired_gain=paired_band(loss,cl)))
    strong=max(comparisons,key=lambda c:c['metrics']['score']);loss_path=out/'external_selection_loss.npz'
    self_loss=np.abs(y-self_prediction)/y.mean(0)
    np.savez_compressed(loss_path,query_ids=pred['query_ids'],normalized_loss=loss,self_normalized_loss=self_loss,strong_normalized_loss=control_losses[strong['kind']])
    record=dict(scope='own_inner_only_external_metric',prediction_branch='fixed_disjoint_role_swap_average',training_risk_not_external_reward=True,
        worker_query_truth_physically_absent=True,worker_RESULT_sha256=sha(out/'RESULT.json'),job_packet_sha256=sha(p['job']),
        truth_packet_sha256=p['truth_sha256'],source_hashes=r['sources'],data_sha256=r['data_sha256'],config=r['config'],
        per_encoder_steps=r['per_encoder_steps'],total_encoder_optimizer_updates=r['total_encoder_optimizer_updates'],completed_steps=r['completed_steps'],metrics=metric(y,prediction),paired_self_metrics=metric(y,self_prediction),paired_disjoint_minus_self=paired_band(loss,self_loss),self_branch_used_for_reward=False,loss_path=str(loss_path),loss_sha256=sha(loss_path),
        actual_local_T2=next(c['metrics'] for c in comparisons if c['kind']=='T2'),baseline_from_hash_bound_control_prediction=True,
        matched_actual_controls=comparisons,strongest_registered_own_inner_control=strong,
        query_ID_sha256=hashlib.sha256(pred['query_ids'].tobytes()).hexdigest(),development_folds_reused=True,
        outer_truth_opened=False,original_confirmation_used=False,official_feedback_used=False,worker_model_optimizer_not_updated=True)
    save(out/'INNER_METRIC.json',record);print(json.dumps(dict(passed=True,completed_steps=r['completed_steps'],metrics=record['metrics']),ensure_ascii=False))
    return record
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--packet',required=True);run(a.parse_args().packet)
