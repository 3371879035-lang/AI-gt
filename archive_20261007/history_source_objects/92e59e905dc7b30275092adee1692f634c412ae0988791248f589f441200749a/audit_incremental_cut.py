"""Audit only unreviewed completed points from one immutable STATE cutoff."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,time,traceback
import numpy as np
from audit_completed_cut import ROOT,OUT,sha,read,write,require
OLD=OUT/'CHECKPOINT_AUDIT_20261002T222219470909Z.json'
def run():
    started=time.monotonic();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');OUT.mkdir(exist_ok=True)
    raw=(ROOT/'STATE.json').read_bytes();state=json.loads(raw.decode('utf-8-sig'));cut=OUT/('STATE_INCREMENTAL_CUTOFF_'+stamp+'.json');cut.write_bytes(raw)
    registry_bytes=(ROOT/'reviewed_jobs.json').read_bytes();registry=json.loads(registry_bytes.decode('utf-8-sig'));registered={r['segment']:r for r in registry['reviewed']}
    previous=read(OLD);prior={r['segment']:r for r in previous['rows']};session=read(ROOT/'SESSION.json');sources=session['sources'];points=[e for e in state['events'] if e['event']=='actual_checkpoint_feedback']
    require(len(points)==state['completed_segments'],'Fixed completed event count')
    require(len(registered)==143 and set(registered)==set(prior),'Exactly the root-reviewed prior143; no full re-audit')
    require(sha(ROOT/'SESSION.json')==previous['SESSION_sha256'] and sources==previous['frozen_sources'],'Exact unchanged SESSION/source group since prior143')
    for n,h in sources.items():require(sha(Path(session['snapshot'])/n)==h,'Frozen source '+n)
    cached={};rows=[];anchors={};last={};data_cache={};control_cache={};controls={};links=0
    def hash_cached(p):
        p=str(Path(p).resolve())
        if p not in cached:cached[p]=sha(p)
        return cached[p]
    try:
        for fold,refs in session['historical_source_refs'].items():
            for kind,c in refs.items():
                require(hash_cached(c['result'])==c['result_sha256'] and hash_cached(c['prediction'])==c['prediction_sha256'],'Registered actual control hashes '+fold+' '+kind)
                cr=read(c['result']);phase=Path(c['result']).parents[2];cs=read(phase/'SESSION.json');actual=cr['source_hashes'] if kind=='C063' else cr['sources']
                require(cr['stage']=='inner' and cr['fold']==fold and actual==cs['sources'],'Actual control samefold source session '+fold+' '+kind)
                if kind=='C063':require(actual==c['source_hashes'],'Exact registered C063 source dictionary')
                for n,h in actual.items():require(hash_cached(Path(cs['snapshot'])/n)==h,'Actual control frozen source '+fold+' '+kind)
                cp=np.load(c['prediction'],allow_pickle=False);control_cache[(fold,kind)]=cp['query_ids'].copy()
                controls.setdefault(fold,{})[kind]=dict(result=c['result'],RESULT_sha256=c['result_sha256'],prediction=c['prediction'],prediction_sha256=c['prediction_sha256'],
                    control_SESSION_path=str(phase/'SESSION.json'),control_SESSION_sha256=hash_cached(phase/'SESSION.json'),actual_source_group=actual)
        events={e['segment']:e for e in points}
        for event in points:
            sid=event['segment'];jid=event['job'];out=ROOT/'results'/sid
            if sid in registered:
                old=registered[sid];p=prior[sid]
                require(old['RESULT_sha256']==event['current_RESULT_sha256']==p['RESULT_sha256'] and old['INNER_METRIC_sha256']==event['current_INNER_METRIC_sha256']==p['INNER_METRIC_sha256'],'Prior registry/event receipt metadata unchanged '+sid)
                last[jid]=dict(checkpoint_path=str(out/'checkpoint.pkl'),checkpoint_sha256=p['artifacts']['checkpoint.pkl'],completed_steps=p['completed_steps'],prior_reviewed_anchor=True,segment=sid)
                continue
            require((out/'RESULT.json').is_file() and(out/'INNER_METRIC.json').is_file() and not(out/'FAILED.json').exists() and not(out/'RUN.lock').exists(),'New point completed atomically '+sid)
            jp=ROOT/'jobs'/(sid+'.json');j=read(jp);r=read(out/'RESULT.json');m=read(out/'INNER_METRIC.json');base=state['jobs'][jid]['base_job'];rh=hash_cached(out/'RESULT.json');mh=hash_cached(out/'INNER_METRIC.json')
            require(rh==event['current_RESULT_sha256'] and mh==event['current_INNER_METRIC_sha256'],'New event receipt hashes '+sid)
            require(r['sources']==j['sources']==base['sources']==sources and r['config']==j['config']==base['config'] and r['seed']==j['seed']==base['seed'],'New source/config/seed binding '+sid)
            require(r['fold']==j['fold']==base['fold'] and r['stage']==j['stage']=='inner','New actual own-inner role '+sid)
            require(r['completed_steps']==r['target_steps']==j['target_steps'] and r['completed_steps'] in state['jobs'][jid]['rungs'],'New actually completed rung '+sid)
            require(r['data_sha256']==j['data_sha256']==base['data_sha256']==hash_cached(j['data']),'New actual blind data hash '+sid)
            packet=session['plans'][j['fold']]['origin_packets'][r['config']['origin']];require(packet['path']==j['data'] and packet['sha256']==r['data_sha256'],'Correct origin/fold packet binding '+sid)
            require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'] and r['external_checkpoint_selection'] and r['prediction_branch']=='literal_lawful_FIT_values' and r['FIT_RNC_or_MAE_not_external_reward'],'New physical worker reward boundary '+sid)
            require(not any(k in r for k in ('metrics','inner_score','selection_y')),'No query metric in worker '+sid)
            artifacts={}
            for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
                artifacts[name]=hash_cached(out/name);require(artifacts[name]==r[key],'New actual artifact '+sid+' '+name)
            require(Path(r['checkpoint_path']).resolve()==(out/'checkpoint.pkl').resolve(),'Latest actual model-state path '+sid)
            z=data_cache.get(j['data'])
            if z is None:
                z=np.load(j['data'],allow_pickle=False);require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(z['fit_ids'])&set(z['query_ids'])),'Physical disjoint blind packet '+sid)
                data_cache[j['data']]=z
            pred=np.load(out/'prediction.npz',allow_pickle=False);require(set(pred.files)=={'query_ids','prediction'} and np.array_equal(pred['query_ids'],z['query_ids']),'New actual prediction IDs '+sid)
            require(pred['prediction'].shape==(len(z['query_ids']),2) and np.isfinite(pred['prediction']).all() and (pred['prediction']>0).all(),'New completed finite two-target prediction '+sid)
            if r['config']['origin']!='dual':require(np.array_equal(pred['prediction'][:,0],z['query_x'][:,22]),'OldIron decode exact '+sid)
            require(m['worker_RESULT_sha256']==rh and m['job_packet_sha256']==hash_cached(jp) and m['source_hashes']==sources and m['data_sha256']==r['data_sha256'] and m['config']==r['config'] and m['completed_steps']==r['completed_steps'],'New independent metric binding '+sid)
            require(m['truth_packet_sha256']==session['plans'][j['fold']]['metric_truth_sha256'],'Truth identity metadata only, file never opened '+sid)
            require(not m['outer_truth_opened'] and not m['original_confirmation_used'] and not m['official_feedback_used'] and m['worker_model_optimizer_not_updated'] and m['baseline_from_hash_bound_control_prediction'],'New no forbidden reward/update '+sid)
            require(m['metrics']==event['current_metrics'] and m['prediction_branch']=='literal_lawful_FIT_values' and m['training_risk_not_external_reward'],'Canonical actual independent reward receipt '+sid)
            require(hash_cached(m['loss_path'])==m['loss_sha256'],'Saved external row-loss byte hash '+sid)
            losses=np.load(m['loss_path'],allow_pickle=False);require(np.array_equal(losses['query_ids'],pred['query_ids']) and m['query_ID_sha256']==hashlib.sha256(pred['query_ids'].tobytes()).hexdigest(),'External paired row-loss IDs '+sid)
            require({c['kind'] for c in m['matched_actual_controls']}=={'T2','forest_time','forest_dual','C063'},'Four registered samefold strong references '+sid)
            for c in m['matched_actual_controls']:
                ref=session['historical_source_refs'][j['fold']][c['kind']]
                require(c['actual_source_RESULT_sha256']==ref['result_sha256'] and c['actual_same_fold_prediction_sha256']==ref['prediction_sha256'] and np.array_equal(control_cache[(j['fold'],c['kind'])],pred['query_ids']),'Actual bound control source/IDs '+sid)
            parent=last.get(jid);require(parent is not None,'Every new resumed chain has earlier reviewed/completed source '+sid)
            require(j['parent_checkpoint']==parent['checkpoint_path'] and j['parent_checkpoint_sha256']==parent['checkpoint_sha256'] and r['completed_steps']>parent['completed_steps'],'Actual latest adjacent link, not selected best '+sid)
            require(hash_cached(j['parent_checkpoint'])==parent['checkpoint_sha256'],'Parent checkpoint actual byte hash '+sid);links+=1
            if parent['prior_reviewed_anchor']:anchors[parent['segment']]=dict(checkpoint_path=parent['checkpoint_path'],checkpoint_sha256=parent['checkpoint_sha256'],reason='Only necessary next-point checkpoint anchor bytes, not a full prior point re-audit')
            curves=read(out/'CURVES.json');require(curves[-1]['step']==r['completed_steps'] and curves[-1]['training']==r['latest_fit_metrics'],'Compact FIT curve/RESULT binding '+sid)
            last[jid]=dict(checkpoint_path=r['checkpoint_path'],checkpoint_sha256=r['checkpoint_sha256'],completed_steps=r['completed_steps'],prior_reviewed_anchor=False,segment=sid)
            rows.append(dict(segment=sid,chain=jid,fold=r['fold'],risk=r['config']['risk'],origin=r['config']['origin'],completed_steps=r['completed_steps'],
                RESULT_path=str(out/'RESULT.json'),RESULT_sha256=rh,INNER_METRIC_path=str(out/'INNER_METRIC.json'),INNER_METRIC_sha256=mh,
                artifact_hashes=artifacts,data_sha256=r['data_sha256'],parent_checkpoint_path=j['parent_checkpoint'],parent_checkpoint_sha256=j['parent_checkpoint_sha256'],
                optimizer_tree_sha256=r['optimizer_tree_sha256'],rng_tree_sha256=r['rng_tree_sha256'],latest_parameter_sha256=r['latest_parameter_sha256']))
        selected=[]
        for jid,row in state['jobs'].items():
            require(last[jid]['completed_steps']==row['completed_steps'] and last[jid]['checkpoint_path']==row['checkpoint_path'] and last[jid]['checkpoint_sha256']==row['checkpoint_sha256'],'Latest source preserved at cutoff '+jid)
            latest_sid=Path(row['last_result']).parent.name;best_sid=Path(row['best_source_result']).parent.name
            require(latest_sid in events and best_sid in events and events[latest_sid]['current_RESULT_sha256']==row['last_RESULT_sha256'] and events[best_sid]['current_RESULT_sha256']==row['best_source_RESULT_sha256'],'Latest/best source comes from actual admitted point '+jid)
            require(events[best_sid]['current_INNER_METRIC_sha256']==row['best_metric_sha256'] and events[best_sid]['current_metrics']==row['best_metrics'],'Selected actual metric preserved '+jid)
            selected.append(dict(chain=jid,latest_segment=latest_sid,latest_steps=row['completed_steps'],latest_RESULT_sha256=row['last_RESULT_sha256'],best_segment=best_sid,best_steps=row['best_steps'],best_RESULT_sha256=row['best_source_RESULT_sha256'],best_metric_sha256=row['best_metric_sha256']))
        admitted=set(events);excluded=[p.name for p in (ROOT/'results').iterdir() if p.is_dir() and p.name not in admitted]
        receipt=OUT/('INCREMENTAL_CHECKPOINT_AUDIT_'+stamp+'.json');record=dict(passed=True,schema='root_registry_incremental_single_STATE_cut_v1',cutoff_UTC=stamp,state_cutoff_path=str(cut),state_cutoff_sha256=hashlib.sha256(raw).hexdigest(),
            SESSION_sha256=sha(ROOT/'SESSION.json'),root_registry_sha256=hashlib.sha256(registry_bytes).hexdigest(),prior_audit_path=str(OLD),prior_audit_sha256=sha(OLD),
            cutoff_completed_points=len(points),prior_reviewed_points_skipped=len(registered),new_completed_points_audited=len(rows),new_adjacent_parentlinks_exact=links,
            frozen_sources=sources,actual_samefold_control_sessions=controls,new_RESULT_metric_path_hash_index=rows,prior_checkpoint_anchor_only_checks=list(anchors.values()),
            selected_latest_sources_preserved=selected,unknown_active_or_aftercut_outputs_excluded=excluded,
            metric_truth_file_reads=0,outer_or689_orofficial_truth_reads=0,optimizer_updates=0,new_training=0,saved_forward_checks=0,full_optimization_trajectory_rebuilds=0,
            model_AdamW_RNG_state_check='Hash-bound checkpoint bytes and RESULT state digests, not unpickled or independently reconstructed',
            running_source_CONTROLLER_STATE_resources_modified=False,no_effectiveness_or_training_failure_claim=True,
            active_chains_at_cutoff=sum(r['status']=='running' for r in state['jobs'].values()),audit_source_sha256=sha(__file__),elapsed_seconds=time.monotonic()-started)
        write(receipt,record);print(json.dumps(dict(passed=True,receipt=str(receipt),sha256=sha(receipt),cutoff_points=len(points),skipped_prior143=len(registered),new_points=len(rows),parentlinks=links),ensure_ascii=False))
    except Exception:
        write(OUT/('INCREMENTAL_CHECKPOINT_AUDIT_FAILED_'+stamp+'.json'),dict(traceback=traceback.format_exc(),state_cutoff_sha256=hashlib.sha256(raw).hexdigest(),new_points_checked=len(rows),no_model_update=True));raise
if __name__=='__main__':run()
