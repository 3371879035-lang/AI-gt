"""Read only atomically completed local checkpoint artifacts; no training."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def local(p):
    p=Path(p).resolve();require(p.is_relative_to(ROOT),'Only this task directory');return p
def stat(v):
    a=np.asarray(v,dtype=np.float64)
    return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()),mean=float(a.mean()))

captured=datetime.now(timezone.utc).isoformat()
session=read(ROOT/'SESSION.json');state=read(ROOT/'STATE.json');live=read(ROOT/'LIVE.json')
for name,h in session['sources'].items():require(sha(local(Path(session['snapshot'])/name))==h,'Frozen source '+name)
paths=list((ROOT/'results').glob('*/RESULT.json'))
complete=[];unscored=[]
for rp in paths:
    out=rp.parent;r=read(rp);job=read(ROOT/'jobs'/(r['id']+'.json'))
    require(r['sources']==session['sources']==job['sources'],'Actual current source binding')
    require(r['config']==job['config'] and r['completed_steps']==job['target_steps'],'Actual completed config/depth')
    require(r['data_sha256']==job['data_sha256'] and sha(local(job['data']))==job['data_sha256'],'Blind input hash')
    for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
        require(sha(out/name)==r[key],'Actual artifact '+name)
    require(r['selection_prediction_branch']=='matched_correct_support' and not r['wrong_branch_metric_reward_used'],'Correct branch only')
    require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'],'Actual physical worker flags')
    c=read(out/'CURVES.json')
    require(c[-1]['step']==r['completed_steps'],'Complete compact curve endpoint')
    if not (out/'INNER_METRIC.json').is_file():
        unscored.append(dict(id=r['id'],completed_steps=r['completed_steps'],reason='Worker complete but independent metric not yet atomically complete'));continue
    m=read(out/'INNER_METRIC.json')
    require(m['worker_RESULT_sha256']==sha(rp) and m['job_packet_sha256']==sha(ROOT/'jobs'/(r['id']+'.json')),'External metric actual source/job')
    require(m['completed_steps']==r['completed_steps'] and not m['outer_truth_opened'],'Actual own-inner checkpoint metric')
    require(m['selection_prediction_branch']=='matched_correct_support' and not m['wrong_branch_or_hinge_used_for_reward'],'Correct-only reward')
    require(sha(local(m['loss_path']))==m['loss_sha256'],'Saved external loss hash only, no labels opened')
    for control in m['matched_actual_controls']:
        require(control['actual_frozen_sources_exact'] and control['actual_IDs_exact'],'Recorded independent strong parent gate')
    complete.append((r,m,c,out))

folds={}
for fold in ('dev0','dev1','dev2'):
    rows=sorted([q for q in complete if q[0]['fold']==fold],key=lambda q:q[0]['completed_steps'])
    require(rows,'At least one actual scored point')
    latest=rows[-1];best=max(rows,key=lambda q:q[1]['metrics']['score']);r,m,c,out=latest
    for prior in rows[:-1]:require(c[:len(prior[2])]==prior[2],'Actual compact curve prefix exact')
    table=[]
    for rr,mm,cc,oo in rows:
        last=cc[-1];ordinary=mm['ordinary_matched_checkpoint'];strong=mm['strongest_registered_own_inner_control']
        require(last['floor_fraction']==0 and last['FIT_support_queries_disjoint'],'Floor and actual FIT roles')
        table.append(dict(step=rr['completed_steps'],FIT_score=last['training']['score'],inner_score=mm['metrics']['score'],
            delta_strong=strong['candidate_combined_delta'],strong_kind=strong['kind'],strong_conditional_band=strong['conditional_paired_gain'],
            delta_ordinary=ordinary.get('candidate_combined_delta'),ordinary_comparison_available=ordinary['available'],
            ordinary_conditional_band=ordinary.get('conditional_paired_gain'),correct_FIT_MAE=last['correct_FIT_MAE'],
            wrong_FIT_MAE=last['wrong_FIT_MAE'],association_gap=last['association_gap'],hinge=last['association_hinge'],
            wrong_correct_prediction_RMS=last['wrong_minus_correct_prediction_RMS'],auxiliary=last['auxiliary'],
            context_entropy=last['context_entropy'],actual_parameter_sha256=last['actual_parameter_sha256'],
            RESULT_sha256=sha(oo/'RESULT.json'),INNER_METRIC_sha256=sha(oo/'INNER_METRIC.json')))
    events=read(out/'STAGES.json');require(len(events)==r['completed_steps'],'Actual complete event count')
    err=max([abs(e['FIT_loss']-(e['FIT_MAE']+.01*e['auxiliary']+.1*e['association_hinge'])) for e in events] or [0.])
    require(err<5e-8,'Actual risk equation')
    require(all(e['FIT_only'] and e['support_queries_disjoint'] for e in events),'FIT episode roles')
    motion=dict(event_count=len(events),risk_equation_max_error=err,
        hinge_active_fraction=float(np.mean([e['association_hinge_active'] for e in events])),
        full_event_association_gap=stat([e['association_gap'] for e in events]),
        full_event_wrong_correct_prediction_RMS=stat([e['wrong_minus_correct_prediction_RMS'] for e in events]),
        last128_association_gap=stat([e['association_gap'] for e in events[-128:]]),
        last128_wrong_correct_prediction_RMS=stat([e['wrong_minus_correct_prediction_RMS'] for e in events[-128:]]),
        last128_label_gradient=stat([e['label_gradient_norm'] for e in events[-128:]]),
        last128_row_attention_gradient=stat([e['row_attention_gradient_norm'] for e in events[-128:]]),
        deranged_support_ID_fraction_min=min(e['deranged_support_ID_fraction'] for e in events),
        label_value_changed_fraction_min=min(e['actual_label_value_changed_fraction'] for e in events),
        actual_network_parameter_states=len({q['actual_parameter_sha256'] for q in c}))
    data=np.load(local(state['jobs']['inner_A_margin_association_'+fold]['base_job']['data']),allow_pickle=False)
    require(set(data.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Blind schema no own-inner truth')
    unit=float(data['fit_y'][:,1].mean());pred=np.load(out/'prediction.npz',allow_pickle=False)
    require(np.array_equal(pred['query_ids'],data['query_ids']) and np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]),'IDs/oldIron exact')
    delta=(pred['prediction'][:,1]-data['query_x'][:,23])/unit
    motion['latest_query_normalized_correction_mean']=float(delta.mean());motion['latest_query_normalized_correction_std']=float(delta.std())
    motion['latest_query_normalized_correction_RMS']=float(np.sqrt(np.mean(delta*delta)))
    best_r,best_m,best_c,best_out=best
    folds[fold]=dict(completed_scored_points=len(rows),latest_steps=r['completed_steps'],best_steps=best_r['completed_steps'],
        latest_score=m['metrics']['score'],best_score=best_m['metrics']['score'],
        latest_delta_strong=m['strongest_registered_own_inner_control']['candidate_combined_delta'],
        best_delta_strong=best_m['strongest_registered_own_inner_control']['candidate_combined_delta'],
        best_strong_conditional_band=best_m['strongest_registered_own_inner_control']['conditional_paired_gain'],
        latest_actual_same_step_ordinary=m['ordinary_matched_checkpoint'],curves=table,association_motion=motion,
        ongoing_status_at_state_capture=state['jobs']['inner_A_margin_association_'+fold]['status'])

report=dict(schema='association_completed_checkpoint_readonly_cut_v1',captured_UTC=captured,
    SESSION_sha256=sha(ROOT/'SESSION.json'),STATE_capture_sha256=hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest(),
    source_hashes=session['sources'],completed_scored_points=sum(x['completed_scored_points'] for x in folds.values()),
    unscored_atomic_worker_completions=unscored,recorded_running_segments_at_capture=list(live['running']),
    artifact_hash_bindings_passed=True,all_completed_compact_curves_read=True,full_latest_event_diagnostics_read=True,
    optimizer_created_or_run=False,model_forward_or_training_run=False,own_inner_truth_packet_opened=False,
    outer_truth_or_original689_or_officialscore_used=False,read_only_scope='This task directory only, no process inspection',
    historical_same_step_comparison_source='Recorded independent INNER_METRIC gates and SESSION reference hashes; original external paths not opened',
    folds=folds,
    interpretation=['These are valid new actual completed own-inner measurements, not final scientific completion.',
        'All three chains are still marked running at capture; partial outcomes are not final model failures.',
        'Small checkpoint score changes alone do not establish context association or stable strong-parent gain.',
        'Wrong-error/hinge are FIT diagnostics, never the external reward.',
        'Query residual correction spread and matched/deranged movement diagnose behavior, not a causal reason proof.',
        'Conditional paired row intervals reuse development folds and do not estimate independent training noise.',
        'Historical ordinary controls use one forward versus two for margin, so equal FLOPs is not claimed.'])
review=ROOT/'readonly_review';review.mkdir(exist_ok=True)
name='CHECKPOINT_CUT_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json'
dest=review/name;dest.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
summary=dict(review=str(dest),review_sha256=sha(dest),completed_points=report['completed_scored_points'],
    running=report['recorded_running_segments_at_capture'],folds={f:{k:v for k,v in row.items() if k not in ('curves','latest_actual_same_step_ordinary','best_strong_conditional_band')} for f,row in folds.items()})
print(json.dumps(summary,ensure_ascii=False,indent=2))
