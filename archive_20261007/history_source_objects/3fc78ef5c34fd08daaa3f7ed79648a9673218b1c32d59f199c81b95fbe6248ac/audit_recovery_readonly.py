"""Single-thread immutable recovery artifact/forward audit, without fitting.

Reads only blind query features and saved external metric receipts. No query
truth packet is opened. Active incomplete rungs are excluded by one STATE cut.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,pickle,sys,time,traceback,gc
import numpy as np
import psutil
REVIEW=Path(__file__).resolve().parent;REP=REVIEW.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    p=Path(p);t=p.with_name(p.name+'.audit.partial');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def need(x,m):
    if not x:raise ValueError(m)
def forbidden(*a,**k):raise RuntimeError('Audit cannot construct optimizer, initialize or train')
def stats(a):
    a=np.asarray(a,float);return dict(mean=float(a.mean()),std=float(a.std()),RMS=float(np.sqrt(np.mean(a*a))),minimum=float(a.min()),maximum=float(a.max()))
def digest_state(s):
    return hashlib.sha256(pickle.dumps(s,protocol=5)).hexdigest()
def run():
    began=time.time();p=psutil.Process(os.getpid());write(REVIEW/'AUDIT_DRIVER.json',dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),audit_source_sha256=sha(__file__)))
    sbytes=(REP/'SESSION.json').read_bytes();s=json.loads(sbytes.decode('utf-8-sig'));statebytes=(REP/'STATE.json').read_bytes();st=json.loads(statebytes.decode('utf-8-sig'))
    (REVIEW/'CAPTURED_STATE.json').write_bytes(statebytes)
    at=datetime.now(timezone.utc).isoformat();source_state=hashlib.sha256(statebytes).hexdigest();source_session=hashlib.sha256(sbytes).hexdigest()
    for n,h in s['sources'].items():need(sha(Path(s['snapshot'])/n)==h,'Running frozen source '+n)
    sys.path.insert(0,s['snapshot'])
    import torch
    from threadpoolctl import threadpool_limits
    import recovery_model,deep_model,column_runtime
    from column_runtime import state_hash
    from common import offline,metric
    recovery_model.Model.fit=forbidden;recovery_model.Model.advance=forbidden;recovery_model.Model.initialize=forbidden
    deep_model.Model.fit=forbidden;deep_model.Model.advance=forbidden;deep_model.Model.initialize=forbidden
    column_runtime.Model.fit=forbidden;torch.optim.AdamW=forbidden
    torch.set_num_threads(1);torch.set_num_interop_threads(1);offline()
    packets={};queryID={}
    for f,p in s['plans'].items():
        need(sha(p['blind_inner'])==p['blind_inner_sha256'],'Blind input '+f)
        z=dict(np.load(p['blind_inner'],allow_pickle=False));need(set(z)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'No physical query truth')
        need(not(set(z['fit_ids'])&set(z['query_ids'])),'FIT/query disjoint');packets[f]=z;queryID[f]=z['query_ids']
    feedback={e['segment']:e for e in st['events'] if e['event']=='actual_checkpoint_feedback'}
    need(len(feedback)==st['completed_segments'],'Exact captured completed-event count')
    rows={};source_hashes_before={};prefix_checks=0;metric_checks=0
    for sid,event in feedback.items():
        out=REP/'results'/sid;rp=out/'RESULT.json';r=read(rp);jp=REP/'jobs'/(sid+'.json');j=read(jp);d=packets[r['fold']]
        need(sha(rp)==event['current_RESULT_sha256'],'Captured RESULT receipt '+sid)
        need(r['id']==j['id']==sid and r['sources']==j['sources']==s['sources'] and r['config']==j['config'],'Actual source/graph '+sid)
        need(r['completed_steps']==j['target_steps']==r['target_steps'],'Actual completed rung')
        need(r['stage']=='inner' and r['data_sha256']==j['data_sha256']==s['plans'][r['fold']]['blind_inner_sha256'],'Actual role/data '+sid)
        need(not any(k in r for k in ('metrics','inner_score','selection_y')) and not any('truth' in k or 'selection' in k for k in j),'Worker query truth not present')
        need(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'],'Declared actual model boundaries')
        for n,k in (('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')):
            need(sha(out/n)==r[k],'Actual artifact hash '+sid+'/'+n);source_hashes_before[str(out/n)]=r[k]
        prediction=dict(np.load(out/'prediction.npz',allow_pickle=False));need(np.array_equal(prediction['query_ids'],d['query_ids']),'Prediction actual IDs')
        need(np.array_equal(prediction['prediction'][:,0],d['query_x'][:,22]),'Old Iron exact')
        mp=out/'INNER_METRIC.json';m=read(mp)
        # Frozen controller records the RESULT digest and actual metric values,
        # rather than a current metric-file digest. Verify that actual contract.
        need(m['metrics']==event['current_metrics'],'Captured actual metric values')
        source_hashes_before[str(mp)]=sha(mp)
        need(m['worker_RESULT_sha256']==sha(rp) and m['job_packet_sha256']==sha(jp),'Metric result/job binding')
        need(m['truth_packet_sha256']==s['plans'][r['fold']]['metric_truth_sha256'],'External query truth identity recorded; no truth packet read')
        lp=Path(m['loss_path']);need(sha(lp)==m['loss_sha256'],'External loss digest');loss=dict(np.load(lp,allow_pickle=False))
        need(np.array_equal(loss['query_ids'],d['query_ids']),'External loss IDs')
        wm=np.mean(loss['normalized_loss'],axis=0);need(np.allclose(wm,[m['metrics']['wmape_iron'],m['metrics']['wmape_time']],rtol=0,atol=2e-15),'Saved metric independent loss aggregation')
        need(abs(100-50*wm.sum()-m['metrics']['score'])<2e-12,'Saved combined metric units');metric_checks+=1
        curves=read(out/'CURVES.json');events=read(out/'STAGES.json')
        need(curves[-1]['step']==r['completed_steps'] and len(events)==r['completed_steps'],'Completed full curve/events')
        need(all(x['step']==i+1 and x['FIT_only'] and x['support_queries_disjoint'] for i,x in enumerate(events)),'Actual FIT-only ordered events')
        if j.get('parent_checkpoint'):
            parent=Path(j['parent_checkpoint']).parent;prev=read(parent/'RESULT.json');need(sha(parent/'checkpoint.pkl')==j['parent_checkpoint_sha256']==prev['checkpoint_sha256'],'Resume actual parent digest')
            pc=read(parent/'CURVES.json');pe=read(parent/'STAGES.json')
            need(curves[:len(pc)]==pc and events[:len(pe)]==pe,'Exact saved full prefix continuation');prefix_checks+=1
        rows[sid]=dict(result=r,metric=m,job=j,curves=curves,events=events,out=out)
    endpoints=[]
    with threadpool_limits(1):
        for family,row in st['jobs'].items():
            for role,path,h in (('latest',row['last_result'],row['last_RESULT_sha256']),('external_best',row['best_source_result'],row['best_source_RESULT_sha256'])):
                need(sha(path)==h,'Captured endpoint RESULT');sid=read(path)['id'];v=rows[sid];r=v['result'];d=packets[r['fold']]
                model=pickle.loads((v['out']/'model.pkl').read_bytes());pk=pickle.loads((v['out']/'checkpoint.pkl').read_bytes());pm=pk['model']
                need(pk['schema']==recovery_model.SCHEMA and pk['completed_steps']==r['completed_steps'],'Latest resumable checkpoint schema')
                expected_identity=dict(data_sha256=r['data_sha256'],sources=r['sources'],stage=r['stage'],fold=r['fold'],config=r['config'],seed=v['job']['seed'])
                need(pk['identity']==expected_identity and model.config==pm.config==r['config'],'Actual checkpoint config/source role')
                need(np.array_equal(model.fit_ids,d['fit_ids']) and np.array_equal(model.query_ids,d['query_ids']),'Saved binding actual IDs')
                order=np.argsort(d['fit_ids'],kind='stable');need(np.array_equal(model.memory_x,d['fit_x'][order]) and np.array_equal(model.memory_y,d['fit_y'][order]),'Saved FIT memory only actual authorized FIT')
                target=(d['fit_y'][order,1:2]-d['fit_x'][order,23:24])/model.unit[1]
                expected_support=target if r['config']['support_residual'] else (d['fit_y'][order,1:2]-model.baseline[1])/model.unit[1]
                need(np.array_equal(model.training_target.numpy(),target.astype('float32')) and np.array_equal(model.memory_target.numpy(),expected_support.astype('float32')),'Actual same-unit support role')
                before=state_hash(model.net.state_dict());need(before==pk['latest_parameter_sha256']==r['latest_parameter_sha256']==state_hash(pm.net.state_dict()),'Actual latest tensors')
                need(model.completed_steps==r['completed_steps'] and model.steps==r['completed_steps'],'External choice references complete latest source')
                pred=model.predict(d['query_x']);saved=dict(np.load(v['out']/'prediction.npz',allow_pickle=False))['prediction'];need(np.array_equal(pred,saved),'Saved model forward bitexact')
                need(np.array_equal(pm.predict(d['query_x']),saved),'Resumable checkpoint model forward bitexact')
                normalized=(pred[:,1]-d['query_x'][:,23])/model.unit[1]
                # Diagnostic label permutation changes only an in-memory support
                # association; it is not a candidate, selection or optimization.
                qz,qcat=model.pre.transform(d['query_x']);indices=model.panel_indices()[0]
                with torch.no_grad():
                    actual,_,_=model.net(qz,qcat,model.memory_z[indices],model.memory_cat[indices],model.memory_target[indices],model.config['mechanism'])
                    permuted,_,_=model.net(qz,qcat,model.memory_z[indices],model.memory_cat[indices],model.memory_target[indices].flip(0),model.config['mechanism'])
                    if r['config']['query_bypass']:
                        bypass=model.net.query_bypass(torch.cat([qz.reshape(len(qz),21),qcat],dim=1)).numpy()
                        main=actual.numpy()-bypass
                    else:bypass=np.zeros_like(actual.numpy());main=actual.numpy()
                    label_effect=permuted.numpy()-actual.numpy()
                    fv=model.fit_values().numpy();fit_pred=model.decode(model.memory_x,fv)
                need(state_hash(model.net.state_dict())==before,'Forward diagnostics cannot change tensors')
                fm=metric(model.memory_y,fit_pred);need(fm==v['curves'][-1]['training']==r['latest_fit_metrics'],'Complete FIT metric forward exact without query truth')
                ev=v['events'];names=('query_bypass_gradient_norm','row_attention_gradient_norm','feature_attention_gradient_norm','auxiliary','FIT_MAE','FIT_loss')
                gradients={n:dict(first=float(ev[0][n]),last=float(ev[-1][n]),maximum=float(max(x[n] for x in ev)),late100_mean=float(np.mean([x[n] for x in ev[-100:]]))) for n in names} if ev else {}
                end=dict(family=family,fold=r['fold'],role=role,step=r['completed_steps'],config=r['config']['id'],model_sha256=r['model_sha256'],checkpoint_sha256=r['checkpoint_sha256'],
                    saved_model_and_checkpoint_forward_exact=True,whole_FIT_metric_forward_exact=True,support_role_formula_exact=True,
                    query_normalized_correction=stats(normalized),query_bypass=stats(bypass),query_main_one_panel=stats(main),
                    support_label_one_panel_permutation_effect=stats(label_effect),query_floor_fraction=float(np.mean(pred[:,1]<=1e-6)),
                    FIT_target_residual=stats(model.training_target.numpy()),FIT_metrics=fm,external_own_inner_metrics=v['metric']['metrics'],
                    FIT_minus_own_inner_combined_score=float(fm['score']-v['metric']['metrics']['score']),gradient_event_summary=gradients,
                    actual_strong_reference=v['metric']['strongest_registered_own_inner_control'],
                    no_optimizer_calls=True,no_query_truth_read=True,diagnostic_permutation_not_candidate=True)
                endpoints.append(end);write(REVIEW/'FORWARD_ENDPOINTS_PARTIAL.json',dict(captured_at=at,captured_state_sha256=source_state,completed_forward_checks=len(endpoints),endpoints=endpoints))
                del model,pm,pk,fv,fit_pred,actual,permuted;gc.collect()
    for p,h in source_hashes_before.items():need(sha(p)==h,'Completed artifact unchanged after read-only audit')
    for n,h in s['sources'].items():need(sha(Path(s['snapshot'])/n)==h,'Frozen source unchanged after audit')
    result=dict(passed=True,captured_at=at,SESSION_sha256=source_session,captured_state_sha256=source_state,captured_completed_segments=st['completed_segments'],
        actual_result_artifact_hash_checks=len(rows),exact_full_event_curve_prefix_checks=prefix_checks,external_saved_loss_metric_unit_checks=metric_checks,
        latest_and_external_best_saved_forward_checks=len(endpoints),audit_schema='immutable_source_and_saved_forward_no_fit_v1',
        full_training_trajectories_rebuilt=False,no_optimizer_creation_or_updates=True,query_truth_packet_read=False,outer_truth_read=False,
        active_segments_excluded=[r['active_segment'] for r in st['jobs'].values() if r['status']=='running'],
        current_status_scope='At one immutable captured STATE cut; active chains may advance after capture',
        endpoint_records=endpoints,development_folds_reused=True,conditional_CI_not_independent_training_noise=True,
        actual_old_controls_not_retrained=True,all_completed_artifacts_and_frozen_sources_unchanged=True,elapsed_seconds=time.time()-began,audit_source_sha256=sha(__file__))
    write(REVIEW/'AUDIT_COMPLETED.json',result);print(json.dumps({k:v for k,v in result.items() if k!='endpoint_records'},ensure_ascii=False))
if __name__=='__main__':
    try:run()
    except Exception:write(REVIEW/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc(),optimizer_not_called=True,read_only_sources=True));raise
