"""Own-inner metric interpreter; the worker receives no query truth."""
from pathlib import Path
import argparse,json,os,hashlib
import numpy as np
from policy import paired_band

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()),
                iron_score=float(100*(1-w[0])),time_score=float(100*(1-w[1])))
def save(p,v):
    p=Path(p);t=p.with_name(p.name+'.metric.partial');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def run(packet):
    p=read(packet);require(p['scope']=='own_inner_only_external_metric','No outer metric support')
    job=read(p['job']);require(job['stage']=='inner' and not any('truth' in k or 'selection' in k for k in job),'Worker packet is label-blind')
    out=Path(job['out']);r=read(out/'RESULT.json')
    require(r['sources']==job['sources'] and r['data_sha256']==job['data_sha256'] and r['config']==job['config'],'Source/data/graph binding')
    require(r['completed_steps']==job['target_steps'],'Actual completed absolute budget')
    require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer']
            and r['external_checkpoint_selection'],'Actual worker truth/selection flags')
    require(r.get('selection_prediction_branch')=='matched_correct_support','Only correct support branch can earn a reward')
    require(r.get('wrong_branch_metric_reward_used') is False,'Wrong branch is diagnostic only')
    require(not any(k in r for k in ('metrics','inner_score','selection_y')),'Worker did not score query truth')
    for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
        require(sha(out/name)==r[key],'Worker artifact hash '+name)
    require(sha(job['data'])==job['data_sha256'],'Blind input identity')
    blind=np.load(job['data'],allow_pickle=False)
    require(set(blind.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical worker blind schema')
    require(not(set(blind['fit_ids'])&set(blind['query_ids'])),'FIT/query identities disjoint')
    prediction=np.load(out/'prediction.npz',allow_pickle=False)
    require(np.array_equal(prediction['query_ids'],blind['query_ids']),'Actual predictionIDs')
    require(sha(p['truth'])==p['truth_sha256'],'Independent own-inner truth identity')
    truth=np.load(p['truth'],allow_pickle=False);require(set(truth.files)=={'y','query_ids'},'Metric-only own-inner packet schema')
    require(np.array_equal(truth['query_ids'],prediction['query_ids']),'Metric same actual IDs')
    y=truth['y'];pred=prediction['prediction'];require(y.shape==pred.shape and y.shape[1]==2 and np.isfinite(pred).all() and (pred>0).all(),'Actual metric shapes/finite')
    loss=np.abs(y-pred)/y.mean(0);loss_path=out/'external_selection_loss.npz'
    np.savez_compressed(loss_path,query_ids=prediction['query_ids'],normalized_loss=loss)
    comparisons=[];control_losses={}
    require(set(p['controls'])=={'T2','forest_time','forest_dual','C063'},'Four actual registered own-inner controls required')
    for name,control in p['controls'].items():
        require(sha(control['result'])==control['result_sha256'] and sha(control['prediction'])==control['prediction_sha256'],
                'Actual control source/prediction hash '+name)
        cr=read(control['result']);require(cr['stage']=='inner' and cr['fold']==job['fold'],'Control same-fold own-inner only')
        phase=Path(control['result']).parents[2];cs=read(phase/'SESSION.json')
        actual_sources=cr['source_hashes'] if name=='C063' else cr['sources']
        require(actual_sources==cs['sources'],'Actual control source bindings '+name)
        if name=='C063':require(actual_sources==control['source_hashes'],'Original C063 source-provenance dictionary')
        for source,h in cs['sources'].items():require(sha(Path(cs['snapshot'])/source)==h,'Actual control frozen source '+name)
        cp=np.load(control['prediction'],allow_pickle=False);require(np.array_equal(cp['query_ids'],truth['query_ids']),'Actual control queryIDs '+name)
        cm=metric(y,cp['prediction']);cl=np.abs(y-cp['prediction'])/y.mean(0);control_losses[name]=cl
        comparisons.append(dict(kind=name,metrics=cm,candidate_combined_delta=metric(y,pred)['score']-cm['score'],
            actual_same_fold_prediction_sha256=control['prediction_sha256'],actual_source_RESULT_sha256=control['result_sha256'],
            actual_frozen_sources_exact=True,actual_IDs_exact=True,conditional_paired_gain=paired_band(loss,cl)))
    strong=max(comparisons,key=lambda c:c['metrics']['score'])
    # Only a measured historical ordinary prediction at this exact budget can
    # be compared; unobserved ordinary checkpoints never receive invented scores.
    ordinary=p['ordinary_checkpoints'];step_key=str(r['completed_steps'])
    if step_key in ordinary['checkpoints']:
        old=ordinary['checkpoints'][step_key]
        require(sha(old['result'])==old['result_sha256'] and sha(old['prediction'])==old['prediction_sha256']
                and sha(old['metric'])==old['metric_sha256'],'Original ordinary checkpoint sources')
        oldr=read(old['result']);oldm=read(old['metric'])
        require(oldr['stage']=='inner' and oldr['fold']==job['fold'] and oldr['completed_steps']==r['completed_steps']
                and oldr['sources']==old['source_hashes'],'Actual same-fold/budget ordinary control')
        oldphase=Path(old['result']).parents[2];olds=read(oldphase/'SESSION.json')
        require(olds['sources']==old['source_hashes'],'Original ordinary source provenance')
        for name,h in olds['sources'].items():require(sha(Path(olds['snapshot'])/name)==h,'Original ordinary frozen source '+name)
        require(oldm['worker_RESULT_sha256']==old['result_sha256'] and not oldm['outer_truth_opened'],
                'Original external ordinary metric provenance')
        op=np.load(old['prediction'],allow_pickle=False)
        require(np.array_equal(op['query_ids'],truth['query_ids']),'Ordinary actual same-ID checkpoint')
        om=metric(y,op['prediction']);ol=np.abs(y-op['prediction'])/y.mean(0)
        ordinary_comparison=dict(available=True,completed_steps=r['completed_steps'],metrics=om,
            candidate_combined_delta=metric(y,pred)['score']-om['score'],conditional_paired_gain=paired_band(loss,ol),
            source_RESULT_sha256=old['result_sha256'],source_prediction_sha256=old['prediction_sha256'],
            source_metric_sha256=old['metric_sha256'],original_source_hashes=old['source_hashes'],
            original_ordinary_control_retrained=False,equal_actual_FLOPs_claimed=False,
            disclosure='Margin computes two forwards and a margin gradient; historical ordinary uses one correct forward.')
    else:
        ordinary_comparison=dict(available=False,completed_steps=r['completed_steps'],
            observed_ordinary_max_steps=ordinary['observed_max_steps'],
            reason='No completed ordinary prediction at this budget; score not fabricated',
            original_ordinary_control_retrained=False,equal_actual_FLOPs_claimed=False)
    # This source-bound reference is available only to the metric interpreter;
    # it is never passed into the worker or used as plateau uncertainty.
    np.savez_compressed(loss_path,query_ids=prediction['query_ids'],normalized_loss=loss,
                        strong_normalized_loss=control_losses[strong['kind']])
    m=metric(y,pred);record=dict(scope='own_inner_only_external_metric',selection_prediction_branch='matched_correct_support',
        wrong_branch_or_hinge_used_for_reward=False,worker_query_truth_physically_absent=True,
        worker_RESULT_sha256=sha(out/'RESULT.json'),job_packet_sha256=sha(p['job']),truth_packet_sha256=p['truth_sha256'],
        completed_steps=r['completed_steps'],metrics=m,loss_path=str(loss_path),loss_sha256=sha(loss_path),
        actual_local_T2=metric(y,blind['query_x'][:,22:24]),
        matched_actual_controls=comparisons,strongest_registered_own_inner_control=strong,
        ordinary_matched_checkpoint=ordinary_comparison,
        query_ID_sha256=hashlib.sha256(prediction['query_ids'].tobytes()).hexdigest(),
        development_folds_reused=True,outer_truth_opened=False,original_confirmation_used=False,
        official_feedback_used=False,worker_model_optimizer_not_updated=True)
    save(out/'INNER_METRIC.json',record)
    print(json.dumps(dict(passed=True,completed_steps=r['completed_steps'],metrics=m),ensure_ascii=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--packet',required=True);run(a.parse_args().packet)
