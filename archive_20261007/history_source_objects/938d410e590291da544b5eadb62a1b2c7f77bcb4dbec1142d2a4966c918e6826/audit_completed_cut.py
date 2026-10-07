"""Single-cut read-only artifact audit. No truth loading or model execution."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,time,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def require(x,m):
    if not x:raise ValueError(m)
def run():
    started=time.monotonic();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');OUT.mkdir(exist_ok=True)
    # Exactly one immutable STATE byte read defines all admitted completed points.
    raw=(ROOT/'STATE.json').read_bytes();state=json.loads(raw.decode('utf-8-sig'));cut=OUT/('STATE_CUTOFF_'+stamp+'.json');cut.write_bytes(raw)
    receipt=OUT/('CHECKPOINT_AUDIT_'+stamp+'.json');session=read(ROOT/'SESSION.json');points=[e for e in state['events'] if e['event']=='actual_checkpoint_feedback']
    require(len(points)==state['completed_segments'],'Cutoff completed event count');checked={};jobs={};rows=[];links=0
    sources=session['sources'];require(len(sources)==11,'11 actual frozen sources')
    for name,h in sources.items():require(sha(Path(session['snapshot'])/name)==h,'Frozen source '+name)
    require(sha(Path(session['snapshot'])/'HISTORY_POLICY_SELECTION.json')==session['policy_selection_sha256'],'Fixed historical selected-policy source')
    def hash_cached(path):
        path=str(Path(path).resolve())
        if path not in checked:checked[path]=sha(path)
        return checked[path]
    try:
        for event in points:
            sid=event['segment'];jid=event['job'];out=ROOT/'results'/sid;jp=ROOT/'jobs'/(sid+'.json')
            require((out/'RESULT.json').is_file() and(out/'INNER_METRIC.json').is_file(),'Only completed atomic metric-bound outputs '+sid)
            require(not(out/'FAILED.json').exists() and not(out/'RUN.lock').exists(),'Completed output has no failed/running marker '+sid)
            r=read(out/'RESULT.json');j=read(jp);m=read(out/'INNER_METRIC.json');base=state['jobs'][jid]['base_job']
            rh=hash_cached(out/'RESULT.json');mh=hash_cached(out/'INNER_METRIC.json')
            require(rh==event['current_RESULT_sha256'] and mh==event['current_INNER_METRIC_sha256'],'Cutoff event actual receipt hashes '+sid)
            require(r['sources']==j['sources']==base['sources']==sources,'Actual source chain '+sid)
            require(r['config']==j['config']==base['config'] and r['seed']==j['seed']==base['seed'],'Fixed graph/seed chain '+sid)
            require(r['stage']==j['stage']==base['stage']=='inner' and r['fold']==j['fold']==base['fold'],'Own-inner actual role '+sid)
            require(r['completed_steps']==r['target_steps']==j['target_steps'] and r['completed_steps'] in state['jobs'][jid]['rungs'],'Actual completed fixed rung '+sid)
            require(r['data_sha256']==j['data_sha256']==base['data_sha256']==hash_cached(j['data']),'Actual source data '+sid)
            require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'] and r['external_checkpoint_selection'],'Worker absence flags '+sid)
            require(r['prediction_branch']=='literal_lawful_FIT_values' and r['FIT_RNC_or_MAE_not_external_reward'] and not any(k in r for k in ('metrics','inner_score','selection_y')),'Literal/external metric protocol '+sid)
            artifacts={}
            for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
                artifacts[name]=hash_cached(out/name);require(artifacts[name]==r[key],'Actual artifact hash '+sid+' '+name)
            require(Path(r['checkpoint_path']).resolve()==(out/'checkpoint.pkl').resolve(),'Actual checkpoint location '+sid)
            z=np.load(j['data'],allow_pickle=False);require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(z['fit_ids'])&set(z['query_ids'])),'Physical blind input schema/role IDs '+sid)
            p=np.load(out/'prediction.npz',allow_pickle=False);require(set(p.files)=={'prediction','query_ids'} and np.array_equal(p['query_ids'],z['query_ids']),'Prediction actual query IDs '+sid)
            require(p['prediction'].shape==(len(z['query_ids']),2) and np.isfinite(p['prediction']).all() and (p['prediction']>0).all(),'Finite positive completed output '+sid)
            if r['config']['origin']!='dual':require(np.array_equal(p['prediction'][:,0],z['query_x'][:,22]),'Frozen oldIron exact '+sid)
            require(m['worker_RESULT_sha256']==rh and m['job_packet_sha256']==hash_cached(jp),'External metric worker/job receipt '+sid)
            require(m['source_hashes']==sources and m['data_sha256']==r['data_sha256'] and m['config']==r['config'] and m['completed_steps']==r['completed_steps'],'External metric graph/data/depth binding '+sid)
            require(m['truth_packet_sha256']==session['plans'][j['fold']]['metric_truth_sha256'],'Separate truth identity metadata only; bytes not opened '+sid)
            require(not m['outer_truth_opened'] and not m['original_confirmation_used'] and not m['official_feedback_used'] and m['worker_model_optimizer_not_updated'],'No forbidden labels/update reported '+sid)
            require(m['prediction_branch']=='literal_lawful_FIT_values' and m['training_risk_not_external_reward'] and m['baseline_from_hash_bound_control_prediction'],'External actual reward protocol '+sid)
            require(hash_cached(m['loss_path'])==m['loss_sha256'],'Actual metric saved loss hash '+sid)
            loss=np.load(m['loss_path'],allow_pickle=False);require(set(loss.files)=={'query_ids','normalized_loss','strong_normalized_loss'} and np.array_equal(loss['query_ids'],p['query_ids']),'External saved paired-ID loss '+sid)
            require(m['query_ID_sha256']==hashlib.sha256(p['query_ids'].tobytes()).hexdigest(),'Actual metric query ID hash '+sid)
            require(m['metrics']==event['current_metrics'],'Event canonical metric equality '+sid)
            require({c['kind'] for c in m['matched_actual_controls']}=={'T2','forest_time','forest_dual','C063'},'Four bound actual strong controls '+sid)
            for c in m['matched_actual_controls']:
                ref=session['historical_source_refs'][j['fold']][c['kind']]
                require(c['actual_source_RESULT_sha256']==ref['result_sha256']==hash_cached(ref['result']) and c['actual_same_fold_prediction_sha256']==ref['prediction_sha256']==hash_cached(ref['prediction']),'Same-fold strong reference hashes '+sid)
            previous=jobs.get(jid)
            if previous is None:require(r['completed_steps']==0 and j.get('parent_checkpoint') is None and j.get('parent_checkpoint_sha256') is None,'Cold new graph zero source '+sid)
            else:
                require(j['parent_checkpoint']==previous['checkpoint_path'] and j['parent_checkpoint_sha256']==previous['checkpoint_sha256']==hash_cached(j['parent_checkpoint']),'Latest adjacent checkpoint link '+sid)
                require(r['completed_steps']>previous['completed_steps'],'No duplicated/rewound rung '+sid);links+=1
            jobs[jid]=r
            curves=read(out/'CURVES.json');stages=read(out/'STAGES.json')
            require(curves[-1]['step']==r['completed_steps'] and len(stages)==r['completed_steps'],'Completed FIT trajectory event/count prefix '+sid)
            require(r['latest_fit_metrics']==curves[-1]['training'],'Reported latest FIT metric binding '+sid)
            if r['completed_steps']:require(stages[-1]['step']==r['completed_steps'] and all(e['FIT_only'] and e['risk']==r['config']['risk'] and e['origin']==r['config']['origin'] for e in stages),'Declared FIT-only risk event prefix '+sid)
            rows.append(dict(segment=sid,chain=jid,fold=r['fold'],risk=r['config']['risk'],origin=r['config']['origin'],completed_steps=r['completed_steps'],RESULT_sha256=rh,INNER_METRIC_sha256=mh,
                artifacts=artifacts,data_sha256=r['data_sha256'],parent_checkpoint_sha256=j.get('parent_checkpoint_sha256'),latest_parameter_sha256=r['latest_parameter_sha256'],optimizer_tree_sha256=r['optimizer_tree_sha256'],rng_tree_sha256=r['rng_tree_sha256']))
        for jid,row in state['jobs'].items():
            require(jid in jobs and jobs[jid]['completed_steps']==row['completed_steps'] and sha(row['last_result'])==row['last_RESULT_sha256'],'Latest STATE source at fixed cutoff '+jid)
            require(hash_cached(row['best_source_result'])==row['best_source_RESULT_sha256'] and hash_cached(row['best_metric_receipt'])==row['best_metric_sha256'],'External selected actual best source hashes '+jid)
        listed={e['segment'] for e in points};excluded=[]
        for path in (ROOT/'results').iterdir():
            if path.is_dir() and path.name not in listed:excluded.append(dict(segment=path.name,reason='Not an ingested complete external metric point in immutable STATE cutoff; no artifact scoring'))
        record=dict(passed=True,schema='read_only_single_state_cut_incremental_artifact_audit_v1',cutoff_time_UTC=stamp,state_cutoff_path=str(cut),state_cutoff_sha256=hashlib.sha256(raw).hexdigest(),
            SESSION_sha256=sha(ROOT/'SESSION.json'),frozen_sources=sources,completed_points=len(rows),actual_chains=len(jobs),adjacent_checkpoint_links_exact=links,rows=rows,
            latest_steps_at_cutoff={jid:r['completed_steps'] for jid,r in jobs.items()},unknown_or_active_outputs_excluded=excluded,
            no_metric_truth_file_opened=True,no_outer_or689_orofficial_truth=True,optimizer_updates=0,saved_forward_checks=0,full_optimization_trajectory_rebuilds=0,
            completed_CURVES_STAGES_prefix_metadata_checked=True,model_optimizer_RNG_bytes_hash_checked_not_unpickled=True,
            STATE_source_runtime_resources_not_modified=True,research_still_active_at_cutoff=any(r['status']=='running' for r in state['jobs'].values()),
            not_effectiveness_or_training_failure_claim=True,elapsed_seconds=time.monotonic()-started,audit_source_sha256=sha(__file__))
        write(receipt,record);print(json.dumps(dict(passed=True,receipt=str(receipt),sha256=sha(receipt),points=len(rows),links=links,optimizer_updates=0,saved_forwards=0),ensure_ascii=False))
    except Exception:
        write(OUT/('CHECKPOINT_AUDIT_FAILED_'+stamp+'.json'),dict(traceback=traceback.format_exc(),state_cutoff_sha256=hashlib.sha256(raw).hexdigest(),completed_point_checks=len(rows),rows=rows,model_optimizer_not_updated=True));raise
if __name__=='__main__':run()
