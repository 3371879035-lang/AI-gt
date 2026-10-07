"""Single terminal-tail audit after the296 cut; no process restart or truth."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,time,traceback
import numpy as np
import psutil
from audit_completed_cut import ROOT,OUT,sha,read,write,require
PRIOR=OUT/'INCREMENTAL_CHECKPOINT_AUDIT_20261002T225340144168Z.json'
FIRST=OUT/'CHECKPOINT_AUDIT_20261002T222219470909Z.json'
def driver_check():
    path=ROOT/'DRIVER.json'
    if not path.exists():return dict(record_present=False,checked_once=True)
    d=read(path);require(set(('pid','created','exe','cmdline'))<=set(d),'Own driver full identity')
    require(any(str(ROOT).lower() in str(v).lower() for v in d['cmdline']),'Only this recorded own driver')
    result=dict(record_present=True,recorded_identity=d,DRIVER_sha256=sha(path),created_checked_before_exe_cmdline=True,checked_once=True,restart_attempted=False)
    try:
        p=psutil.Process(d['pid']);created=p.create_time()
        if abs(created-d['created'])>.001:return dict(result,alive=False,reason='Recorded creation mismatch; no exe/cmdline read on reusedPID')
        same=p.exe().lower()==d['exe'].lower() and p.cmdline()==d['cmdline'];return dict(result,alive=bool(same and p.is_running()),exact_recorded_identity=same)
    except psutil.NoSuchProcess:return dict(result,alive=False,reason='Own recorded process normally absent')
    except psutil.Error as e:raise RuntimeError('Own driver identity uncertain; no restart or process action') from e
def run():
    started=time.monotonic();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');raw=(ROOT/'STATE.json').read_bytes();state=json.loads(raw.decode('utf-8-sig'));cut=OUT/('STATE_TERMINAL_CUTOFF_'+stamp+'.json');cut.write_bytes(raw)
    previous=read(PRIOR);oldstate=read(previous['state_cutoff_path']);oldpoints={e['segment']:e for e in oldstate['events'] if e['event']=='actual_checkpoint_feedback'};points=[e for e in state['events'] if e['event']=='actual_checkpoint_feedback'];events={e['segment']:e for e in points};session=read(ROOT/'SESSION.json')
    require(len(oldpoints)==296==previous['cutoff_completed_points'] and len(points)==state['completed_segments'],'Declared prior296 and actual terminal cutoff')
    require(set(oldpoints)<=set(events) and all(events[k]==v for k,v in oldpoints.items()),'Prior296 actual event metadata preserved, artifacts not reread')
    require(sha(ROOT/'SESSION.json')==previous['SESSION_sha256'] and session['sources']==previous['frozen_sources'],'Terminal source/session unchanged')
    sources=session['sources']
    for n,h in sources.items():require(sha(Path(session['snapshot'])/n)==h,'Terminal frozen source '+n)
    last={jid:dict(checkpoint_path=row['checkpoint_path'],checkpoint_sha256=row['checkpoint_sha256'],completed_steps=row['completed_steps']) for jid,row in oldstate['jobs'].items()}
    rows=[];anchors=[];control_checks={};terminal={};saved_sources={};hashcache={}
    def hc(p):
        p=str(Path(p).resolve())
        if p not in hashcache:hashcache[p]=sha(p)
        return hashcache[p]
    try:
        for event in points:
            sid=event['segment'];jid=event['job']
            if sid in oldpoints:continue
            out=ROOT/'results'/sid;jp=ROOT/'jobs'/(sid+'.json');require((out/'RESULT.json').is_file() and(out/'INNER_METRIC.json').is_file() and not(out/'FAILED.json').exists() and not(out/'RUN.lock').exists(),'Atomic final completed point only '+sid)
            r=read(out/'RESULT.json');j=read(jp);m=read(out/'INNER_METRIC.json');base=state['jobs'][jid]['base_job'];rh=hc(out/'RESULT.json');mh=hc(out/'INNER_METRIC.json')
            require(rh==event['current_RESULT_sha256'] and mh==event['current_INNER_METRIC_sha256'],'Tail actual event receipt hashes '+sid)
            require(r['sources']==j['sources']==base['sources']==sources and r['config']==j['config']==base['config'] and r['seed']==j['seed']==base['seed'],'Tail source/config/seed binding '+sid)
            require(r['stage']==j['stage']=='inner' and r['fold']==j['fold']==base['fold'] and r['completed_steps']==r['target_steps']==j['target_steps'],'Tail role/completed depth '+sid)
            require(r['data_sha256']==j['data_sha256']==base['data_sha256']==hc(j['data']),'Tail lawful blind data hash '+sid)
            packet=session['plans'][j['fold']]['origin_packets'][r['config']['origin']];require(packet['path']==j['data'] and packet['sha256']==r['data_sha256'],'Tail actual origin schema binding '+sid)
            artifacts={}
            for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:artifacts[name]=hc(out/name);require(artifacts[name]==r[key],'Tail actual artifact '+sid+' '+name)
            require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'] and r['external_checkpoint_selection'] and r['prediction_branch']=='literal_lawful_FIT_values' and r['FIT_RNC_or_MAE_not_external_reward'],'Tail external selection/worker absence '+sid)
            require(m['worker_RESULT_sha256']==rh and m['job_packet_sha256']==hc(jp) and m['source_hashes']==sources and m['data_sha256']==r['data_sha256'] and m['config']==r['config'] and m['completed_steps']==r['completed_steps'],'Tail metric source/graph binding '+sid)
            require(m['truth_packet_sha256']==session['plans'][j['fold']]['metric_truth_sha256'] and not m['outer_truth_opened'] and not m['original_confirmation_used'] and not m['official_feedback_used'],'Tail only metadata identity of unread metric truth '+sid)
            require(m['metrics']==event['current_metrics'] and m['baseline_from_hash_bound_control_prediction'] and m['worker_model_optimizer_not_updated'],'Tail canonical external score provenance '+sid)
            require(hc(m['loss_path'])==m['loss_sha256'],'Tail external saved rowloss hash '+sid)
            z=np.load(j['data'],allow_pickle=False);pred=np.load(out/'prediction.npz',allow_pickle=False);require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and np.array_equal(z['query_ids'],pred['query_ids']) and np.isfinite(pred['prediction']).all() and (pred['prediction']>0).all(),'Tail physical blind packet/saved output IDs '+sid)
            if r['config']['origin']!='dual':require(np.array_equal(pred['prediction'][:,0],z['query_x'][:,22]),'Tail oldIron exact '+sid)
            for c in m['matched_actual_controls']:
                kind=c['kind'];ref=session['historical_source_refs'][j['fold']][kind]
                require(c['actual_source_RESULT_sha256']==ref['result_sha256']==hc(ref['result']) and c['actual_same_fold_prediction_sha256']==ref['prediction_sha256']==hc(ref['prediction']),'Tail actual samefold control '+kind)
                cr=read(ref['result']);phase=Path(ref['result']).parents[2];cs=read(phase/'SESSION.json');groups=cr['source_hashes'] if kind=='C063' else cr['sources'];require(cr['stage']=='inner' and cr['fold']==j['fold'] and groups==cs['sources'],'Tail control source session '+kind)
                for n,h in groups.items():require(hc(Path(cs['snapshot'])/n)==h,'Tail actual control frozen source '+kind)
                cp=np.load(ref['prediction'],allow_pickle=False);require(np.array_equal(cp['query_ids'],pred['query_ids']),'Tail actual control queryIDs '+kind)
                control_checks[j['fold']+'|'+kind]=dict(source_RESULT_sha256=ref['result_sha256'],prediction_sha256=ref['prediction_sha256'],SESSION_path=str(phase/'SESSION.json'),SESSION_sha256=hc(phase/'SESSION.json'),source_group=groups)
            parent=last[jid];require(j['parent_checkpoint']==parent['checkpoint_path'] and j['parent_checkpoint_sha256']==parent['checkpoint_sha256']==hc(j['parent_checkpoint']) and r['completed_steps']>parent['completed_steps'],'Tail latest parent checkpoint anchor '+sid)
            anchors.append(dict(checkpoint_path=parent['checkpoint_path'],checkpoint_sha256=parent['checkpoint_sha256'],prior_reviewed_anchor=parent['completed_steps']<=oldstate['jobs'][jid]['completed_steps']))
            curves=read(out/'CURVES.json');require(curves[-1]['step']==r['completed_steps'] and curves[-1]['training']==r['latest_fit_metrics'],'Tail compact curve final binding '+sid)
            last[jid]=dict(checkpoint_path=r['checkpoint_path'],checkpoint_sha256=r['checkpoint_sha256'],completed_steps=r['completed_steps'])
            rows.append(dict(segment=sid,chain=jid,completed_steps=r['completed_steps'],RESULT_path=str(out/'RESULT.json'),RESULT_sha256=rh,INNER_METRIC_path=str(out/'INNER_METRIC.json'),INNER_METRIC_sha256=mh,artifact_hashes=artifacts,parent_checkpoint_sha256=j['parent_checkpoint_sha256'],data_sha256=r['data_sha256']))
        for jid,row in state['jobs'].items():
            require(last[jid]['checkpoint_path']==row['checkpoint_path'] and last[jid]['checkpoint_sha256']==row['checkpoint_sha256'] and last[jid]['completed_steps']==row['completed_steps'],'Terminal latest checkpoint source retained '+jid)
            lsid=Path(row['last_result']).parent.name;bsid=Path(row['best_source_result']).parent.name
            require(lsid in events and bsid in events and row['last_RESULT_sha256']==events[lsid]['current_RESULT_sha256'] and row['best_source_RESULT_sha256']==events[bsid]['current_RESULT_sha256'] and row['best_metric_sha256']==events[bsid]['current_INNER_METRIC_sha256'] and row['best_metrics']==events[bsid]['current_metrics'],'Terminal selected/latest actual sources retained '+jid)
            saved_sources[jid]=dict(latest_steps=row['completed_steps'],latest_RESULT_path=row['last_result'],latest_RESULT_sha256=row['last_RESULT_sha256'],best_steps=row['best_steps'],best_RESULT_path=row['best_source_result'],best_RESULT_sha256=row['best_source_RESULT_sha256'],best_metric_sha256=row['best_metric_sha256'],status=row['status'])
        for name in ('COMPLETED.json','REPORT.json','FAILED.json'):
            path=ROOT/name
            if not path.exists():continue
            marker=read(path);terminal[name]=dict(path=str(path),sha256=sha(path),record=marker)
            if name=='COMPLETED.json':
                require(marker['source_hashes']==sources and marker['completed_segments']==len(points),'Terminal normal completion source/count')
                actual_counts={k:sum(r['status']==k for r in state['jobs'].values()) for k in sorted({r['status'] for r in state['jobs'].values()})};require(marker['counts']==actual_counts,'Terminal status count binding')
                require(marker['history_policy_selection_sha256']==session['policy_selection_sha256'] and marker['feedback_model_sha256']==state['feedback_model_sha256'],'Terminal immutable policy/actual feedback binding')
        driver=driver_check();receipt=OUT/('TERMINAL_TAIL_AUDIT_'+stamp+'.json')
        record=dict(passed=True,schema='single_cut_296plus_terminal_tail_hash_audit_v1',state_cutoff_path=str(cut),state_cutoff_sha256=hashlib.sha256(raw).hexdigest(),cutoff_UTC=stamp,SESSION_sha256=sha(ROOT/'SESSION.json'),
            prior296_audit_path=str(PRIOR),prior296_audit_sha256=sha(PRIOR),prior_points_not_reaudited=296,total_completed_points=len(points),new_completed_points=len(rows),new_RESULT_metric_path_hash_index=rows,necessary_parent_checkpoint_anchors=anchors,
            samefold_control_SESSION_sources=control_checks,terminal_markers_observed_once=terminal,own_DRIVER_checked_once=driver,latest_selected_sources_retained=saved_sources,
            optimizer_updates=0,metric_truth_file_reads=0,outer_or689_orofficial_truth_reads=0,saved_forward_checks=0,full_optimization_trajectory_rebuilds=0,
            frozen_source_STATE_resources_not_modified=True,no_wait_no_restart=True,no_effectiveness_claim=True,elapsed_seconds=time.monotonic()-started,audit_source_sha256=sha(__file__))
        write(receipt,record);print(json.dumps(dict(passed=True,receipt=str(receipt),sha256=sha(receipt),new_points=len(rows),total_points=len(points),terminal_markers=list(terminal),driver_alive=driver.get('alive')),ensure_ascii=False))
    except Exception:write(OUT/('TERMINAL_TAIL_AUDIT_FAILED_'+stamp+'.json'),dict(traceback=traceback.format_exc(),state_cutoff_sha256=hashlib.sha256(raw).hexdigest(),new_points_checked=len(rows),no_model_update=True));raise
if __name__=='__main__':run()
