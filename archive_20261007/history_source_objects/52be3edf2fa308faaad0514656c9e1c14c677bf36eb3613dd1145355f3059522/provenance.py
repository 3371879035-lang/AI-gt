"""Read-only, source-bound external-selection provenance for recovery workers.

Never reads query truth, optimizes, creates blind refit jobs, or mutates research
STATE. A selected worker artifact contains the latest tensor at that historical
rung; it is not the selected_state in a later continuation checkpoint.
"""
import hashlib,json,os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RECOVERY=ROOT/'representation_recovery_v1'
CORE=ROOT/'deep_transformer'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.bridge.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def session_gate(session=None):
    s=session or read(RECOVERY/'SESSION.json');core=read(CORE/'SESSION.json')
    for name,h in s['sources'].items():require(sha(Path(s['snapshot'])/name)==h,'Recovery frozen source '+name)
    for name in ('common.py','column_runtime.py','deep_model.py'):
        require(s['sources'][name]==core['sources'][name],'Preserved actual core '+name)
    return s
def worker_point(path,s,expected_hash=None):
    p=Path(path);r=read(p)
    if expected_hash:require(sha(p)==expected_hash,'Recorded RESULT changed')
    require(r['stage']=='inner' and r['sources']==s['sources'],'Recovery actual own-inner source')
    require(r['config'] in s['grammar'],'Actual registered recovery factor config')
    require(r['data_sha256']==s['plans'][r['fold']]['blind_inner_sha256'],'Actual own-inner blind data')
    require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'] and r['external_checkpoint_selection'],'Physical blind worker flags')
    require(not any(k in r for k in ('metrics','inner_score','selection_y')),'Worker metric schema')
    require(r['steps']==r['completed_steps']==r['target_steps'],'Worker artifact is latest at its actual completed rung')
    for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
        require(sha(p.parent/name)==r[key],'Actual completed artifact '+name)
    jp=RECOVERY/'jobs'/(r['id']+'.json');j=read(jp)
    require(j['stage']=='inner' and j['sources']==s['sources'] and j['config']==r['config'] and j['seed']==s['seed'] and j['data_sha256']==r['data_sha256'] and j['target_steps']==r['completed_steps'],'Actual launched worker packet')
    require(not any('truth' in k or 'selection' in k for k in j),'Blind worker packet')
    require(sha(j['data'])==j['data_sha256'],'Blind source data hash')
    with np.load(j['data'],allow_pickle=False) as d, np.load(p.parent/'prediction.npz',allow_pickle=False) as pred:
        require(set(d.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical blind data keys')
        require(not(set(d['fit_ids'])&set(d['query_ids'])),'Actual FIT/query ID roles')
        require(np.array_equal(pred['query_ids'],d['query_ids']),'Actual prediction IDs')
        require(np.array_equal(pred['prediction'][:,0],d['query_x'][:,22]),'Old Iron exact')
        ids_digest=hashlib.sha256(d['query_ids'].tobytes()).hexdigest()
    curves=read(p.parent/'CURVES.json');events=read(p.parent/'STAGES.json')
    require(curves[-1]['step']==r['completed_steps'] and all('selection' not in c for c in curves),'FIT-only curves and final checkpoint')
    require([e['step'] for e in events]==list(range(1,r['completed_steps']+1)),'Full FIT events actual budget')
    metric_path=p.parent/'INNER_METRIC.json';m=read(metric_path)
    require(m['scope']=='own_inner_only_external_metric' and m['worker_RESULT_sha256']==sha(p) and m['job_packet_sha256']==sha(jp),'External metric binding to historical latest worker')
    require(m['completed_steps']==r['completed_steps'] and m['truth_packet_sha256']==s['plans'][r['fold']]['metric_truth_sha256'],'External own-inner source/step identity')
    require(m['query_ID_sha256']==ids_digest and not m['outer_truth_opened'] and not m['official_feedback_used'],'Own-inner metric scope')
    require(sha(m['loss_path'])==m['loss_sha256'],'Actual per-row own-inner loss binding')
    with np.load(m['loss_path'],allow_pickle=False) as loss:
        require(hashlib.sha256(loss['query_ids'].tobytes()).hexdigest()==ids_digest,'Loss actual IDs')
        require(abs(float(100-50*loss['normalized_loss'].mean(0).sum())-m['metrics']['score'])<1e-10,'Canonical combined metric from retained losses')
    require({c['kind'] for c in m['matched_actual_controls']}=={'T2','forest_time','forest_dual','C063'},'Four actual same-fold own-inner controls')
    return dict(result_path=str(p.resolve()),result=r,metric=m,metric_path=str(metric_path),job_path=str(jp),query_ID_sha256=ids_digest,
        result_sha256=sha(p),metric_sha256=sha(metric_path),job_sha256=sha(jp))
def externally_selected(row,s,for_export=False):
    selected=worker_point(row['best_source_result'],s,row['best_source_RESULT_sha256'])
    r=selected['result'];m=selected['metric']
    require(row['best_steps']==r['completed_steps'] and row['best_metrics']==m['metrics'],'External best at real completed historical rung')
    require(row['best_metric_receipt']==selected['metric_path'] and row['best_metric_sha256']==selected['metric_sha256'],'External best metric receipt')
    require(row['completed_steps']>=r['completed_steps'],'Current observation includes selected point')
    if for_export:
        require(row['completed_steps']>=8192,'Cold minimum observation is unfinished')
        require(r['completed_steps']>0,'Step-zero inherited parent is not a new candidate')
    return selected
def recipe_from_selected_result(result_path):
    s=session_gate();state=read(RECOVERY/'STATE.json');target=Path(result_path).resolve()
    matches=[row for row in state['jobs'].values() if row.get('best_source_result') and Path(row['best_source_result']).resolve()==target]
    require(len(matches)==1,'Recipe must refer to actual externally selected source, not merely latest continuation')
    row=matches[0];p=externally_selected(row,s,for_export=True);r=p['result']
    return dict(candidate=r['config']['id']+'_'+r['fold']+'_step'+str(r['completed_steps']),config=r['config'],
        fixed_steps=r['completed_steps'],seed=s['seed'],origin='time',source_result=p['result_path'],source_result_sha256=p['result_sha256'],
        source_job_packet=p['job_path'],source_job_packet_sha256=p['job_sha256'],source_job=r['id'],own_inner_fold=r['fold'],
        completed_observation_steps=row['completed_steps'],sources=s['sources'],snapshot=s['snapshot'],
        worker_session=str(RECOVERY/'SESSION.json'),worker_session_sha256=sha(RECOVERY/'SESSION.json'),
        external_best_metric_receipt=p['metric_path'],external_best_metric_sha256=p['metric_sha256'],
        source_of_budget='externally selected actual completed latest-model rung after minimum cold observation',
        model_entry='recovery_model.py',selection_supplied=False,outer_test_or_official_tuning=False,official_score=None,
        bridge_source=str(Path(__file__).resolve()),bridge_source_sha256=sha(__file__),
        development_folds_reused=True,improvement_not_established_by_engineering_gate=True)
