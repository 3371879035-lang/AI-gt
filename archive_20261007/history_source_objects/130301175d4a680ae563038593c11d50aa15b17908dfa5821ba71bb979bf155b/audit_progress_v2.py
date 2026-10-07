"""Read-only source-bound audit of actual completed V2 checkpoint segments.

No optimizer construction, training, external calls, outer truth, or cap change.
Only hashes, saved-state inference, own-inner metrics, and known-tree replay.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import copy,hashlib,importlib.util,json,pickle,sys,time
import numpy as np
from threadpoolctl import threadpool_limits

TASK=Path('D:/AI+钢铁/research/overnight_breakthrough_20261003')
HERE=TASK/'orchestration_v2'
RUN=TASK/'orchestration/deep_v2_run'
OLD=TASK/'orchestration/deep_run'
CORE=TASK/'deep_transformer'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def write(p,d):
    p=Path(p);t=p.with_name(p.name+'.audit.partial');t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def load_module(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))
def paired(path,h,ids):
    require(sha(path)==h,'Actual loss file hash')
    d=dict(np.load(path,allow_pickle=False));require(np.array_equal(d['query_ids'],ids),'Same query-ID loss pairing');return d['normalized_loss']
def state_equal(a,b):
    import torch
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b,equal_nan=True)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(state_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(state_equal(x,y) for x,y in zip(a,b))
    return a==b

def audit():
    started=time.time();s=read(RUN/'SESSION.json');startstate=read(RUN/'STATE.json')
    for name,h in s['v2_sources'].items():require(sha(Path(s['v2_snapshot'])/name)==h,'Frozen V2source')
    for name,h in s['base_sources'].items():require(sha(Path(s['base_snapshot'])/name)==h,'Frozen basesource')
    sys.path.insert(0,s['base_snapshot'])
    from deep_model import state_hash
    import torch
    torch.set_num_threads(1)
    policy=load_module(Path(s['v2_snapshot'])/'policy_v2.py','audit_actual_v2_policy')
    verifier=load_module(CORE/'verification.py','audit_actual_v2_verification')
    exporter=load_module(CORE/'full_export.py','audit_actual_v2_export')
    core_session=read(CORE/'SESSION.json')
    oldstate=read(OLD/'STATE.json')
    # Audit receipts are scalar aggregates; filter to actual inner records only.
    cpath=TASK/'baseline_recovery/matched_control/independent_audit/AUDIT_REVIEW.json'
    cinner=[r for r in read(cpath)['dual_metric_records'] if r['stage']=='inner']
    require(len(cinner)==3,'Three actualC063 inner-only metric records')
    baseline={}
    for fold in ('dev0','dev1','dev2'):
        plan=core_session['plans'][fold];require(sha(plan['inner'])==plan['inner_sha256'],'Actual innerdata')
        d=dict(np.load(plan['inner'],allow_pickle=False))
        require(set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids','selection_y','parent_prediction'},'Inner physical roles')
        require(not(set(d['fit_ids'])&set(d['query_ids'])),'FIT-query disjoint IDs')
        c=next(r for r in cinner if r['fold']==fold)
        ccontext=TASK/'baseline_recovery/matched_control/contexts'/(fold+'_inner_C063.npz')
        with np.load(ccontext,allow_pickle=False) as cz:
            require(np.array_equal(cz['fit_ids'],d['fit_ids']) and np.array_equal(cz['query_ids'],d['query_ids']),
                    'ActualC063 same-fold FIT/query IDs')
        oldfold=[read(Path(row['last_result'])) for row in oldstate['jobs'].values()
                 if row['base_job']['fold']==fold]
        actualstrong=max([r['matched_local_T2'] for r in oldfold],key=lambda x:x['score'])
        # Actual forest references, not max over any outer feedback.
        v32=Path('D:/AI+钢铁/research/bold_search_20261002/column_origin_v32')
        f=read(v32/'OUTER_FREEZE.json')
        chosen=next(x for x in f['selected'] if x['fold']==fold and x['role']=='previous_winner')
        source=v32/'results'/chosen['source_job']/'RESULT.json'
        rr=read(source);p=dict(np.load(source.parent/'prediction.npz',allow_pickle=False))
        require(sha(source.parent/'prediction.npz')==rr['prediction_sha256'],'Actual forest/T2 source pred hash')
        require(np.array_equal(p['query_ids'],d['query_ids']),'Actual strong reference same-fold query IDs')
        strong=metric(d['selection_y'],p['prediction'])
        baseline[fold]=dict(actual_C063=c['candidate'],actual_C063_W07_parent=c['parent'],
            actual_T2=metric(d['selection_y'],d['parent_prediction']),
            historical_own_inner_selected_T2_or_forest=strong,
            historical_strong_source=str(source),historical_strong_SOURCE_RESULT_sha256=sha(source),
            C063_audit_receipt_sha256=sha(cpath),query_ID_sha256=hashlib.sha256(d['query_ids'].tobytes()).hexdigest())
        baseline[fold]['C063_same_FIT_query_ID_gate_passed']=True
        baseline[fold]['C063_inner_context_sha256']=sha(ccontext)
    paths=sorted((RUN/'results').glob('*/RESULT.json'))
    rows=[];families={};last_context={};bridge_checks=[]
    for path in paths:
        r=read(path);jobpath=RUN/'jobs'/(r['id']+'.json');j=read(jobpath);out=path.parent
        require(r['stage']==j['stage']=='inner','Own-inneronly actual segment')
        require(r['sources']==j['sources']==s['base_sources'] and r['v2_sources']==j['v2_sources']==s['v2_sources'],'Sources binding')
        require(j['config']==r['config'] and j['seed']==core_session['seed'],'Config/seed binding')
        require(r['completed_steps']==j['target_steps'] and r['completed_steps']<=32768,'Absolute finitecap')
        require(sha(j['data'])==j['data_sha256']==r['data_sha256'],'Own-innerdata hash')
        d=dict(np.load(j['data'],allow_pickle=False));ids=d['query_ids'];y=d['selection_y'];unit=y.mean(0)
        require(not(set(d['fit_ids'])&set(ids)),'FIT-query physical exclusion')
        for name,key in [('checkpoint.pkl','checkpoint_sha256'),('model.pkl','model_sha256'),
                         ('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
            require(sha(out/name)==r[key],'Actual artifact hash '+name)
        require(sha(j['parent_checkpoint'])==j['parent_checkpoint_sha256'],'Actual resumed parent checkpoint')
        curves=read(out/'CURVES.json');events=read(out/'STAGES.json')
        parent=pickle.loads(Path(j['parent_checkpoint']).read_bytes())
        cp=pickle.loads((out/'checkpoint.pkl').read_bytes());latest=cp['model'];best=pickle.loads((out/'model.pkl').read_bytes())
        require(cp['identity']==dict(data_sha256=j['data_sha256'],sources=s['base_sources'],stage='inner',fold=j['fold']), 'Checkpoint source/data/role identity')
        require(latest.completed_steps==r['completed_steps']==cp['completed_steps'],'Latest budget')
        require(latest.steps==r['steps']==cp['selected_steps'],'Actual best step')
        require(latest.curves==curves and latest.events==events,'Actual fullcurve/event state')
        require(curves[:len(parent['model'].curves)]==parent['model'].curves,'Oldcurve prefix retained exact')
        require(events[:len(parent['model'].events)]==parent['model'].events,'Oldevent prefix retained exact')
        require(len(events)==r['completed_steps'] and [e['step'] for e in events]==list(range(1,r['completed_steps']+1)),'Every actualupdate logged once')
        require(all(e['FIT_only'] and e['support_queries_disjoint'] for e in events),'All actualgradientrolesFIT-only')
        require(state_hash(latest.net.state_dict())==cp['latest_parameter_sha256']==r['latest_parameter_sha256'],'Actual latestnet hash')
        require(state_hash(latest.selected_state)==cp['selected_parameter_sha256']==state_hash(best.net.state_dict()),'Selected bestnet hash')
        require(np.array_equal(latest.fit_ids,d['fit_ids']) and np.array_equal(latest.query_ids,ids),'Checkpoint actualIDs')
        require(np.array_equal(latest.memory_ids,np.sort(d['fit_ids'])) and not(set(latest.memory_ids)&set(ids)),'Actual lawfulmemory IDs')
        require(state_equal(latest.rng.bit_generator.state,cp['numpy_rng']),'Continuation NumPy RNG preserved')
        require(cp['optimizer']['state'] and all(float(g['lr'])==r['config']['lr'] and float(g['weight_decay'])==r['config']['weight_decay'] for g in cp['optimizer']['param_groups']),'Actual optimizer unchanged config/state')
        rng_before=copy.deepcopy(latest.rng.bit_generator.state);torch_before=torch.get_rng_state().clone()
        with threadpool_limits(1):
            lp=latest.predict(d['query_x']);bp=best.predict(d['query_x'])
        stored=dict(np.load(out/'prediction.npz',allow_pickle=False));require(np.array_equal(stored['query_ids'],ids) and np.array_equal(stored['prediction'],bp),'Saved best inference exact')
        require(metric(y,lp)==r['v2_latest_metrics']==curves[-1]['selection'],'Latest inference/metric exact')
        require(metric(y,bp)==r['metrics'],'Best inference/metric exact')
        selected=[c for c in curves if c['step']==r['steps']][-1]
        require(selected['selection']==r['metrics'] and r['metrics']['score']==max(c['selection']['score'] for c in curves),'Selected actualown-inner best completed point')
        require(state_equal(rng_before,latest.rng.bit_generator.state) and torch.equal(torch_before,torch.get_rng_state()),'Inference leavesRNG unchanged')
        require(sha(out/'checkpoint.pkl')==r['checkpoint_sha256'],'Diagnostic leavescheckpoint unchanged')
        losses=paired(r['v2_latest_loss_path'],r['v2_latest_loss_sha256'],ids)
        bestloss=paired(r['inner_loss_path'],r['selection_loss_rows_sha256'],ids)
        require(np.array_equal(losses,np.abs(y-lp)/unit) and np.array_equal(bestloss,np.abs(y-bp)/unit),'Both actuallatest/best loss arrays exact')
        parentpred=parent['model'].predict(d['query_x']);parentloss=np.abs(y-parentpred)/unit
        parentbest=copy.deepcopy(parent['model']);parentbest.select_for_inference();oldbestpred=parentbest.predict(d['query_x']);oldbestloss=np.abs(y-oldbestpred)/unit
        adjacent=policy.paired_band(losses,parentloss);vsinc=policy.paired_band(losses,oldbestloss)
        require(abs(adjacent['gain']-(r['latest_inner_score']-metric(y,parentpred)['score']))<1e-10,'Pairgain scoreunits exact')
        family=r['id'].split('__v2_to')[0]
        raw=dict(segment=r['id'],family=family,fold=r['fold'],origin=r['config']['origin'],mechanism=r['config']['mechanism'],
                 RESULT_sha256=sha(path),job_packet_sha256=sha(jobpath),source_hashes=s['base_sources'],v2_source_hashes=s['v2_sources'],
                 previous_steps=parent['completed_steps'],completed_steps=r['completed_steps'],selected_steps=r['selected_steps'],
                 latest_metrics=r['v2_latest_metrics'],selected_metrics=r['metrics'],latest_FIT=curves[-1]['training'],selected_FIT=selected['training'],
                 latest_minus_best_score=r['v2_latest_metrics']['score']-r['metrics']['score'],adjacent_latest_gain=adjacent,latest_vs_prior_best=vsinc,
                 exact_hash_curve_events_ID_saved_latest_best=True,optimizer_RNG_checkpoint_preserved=True,
                 old_optimization_steps_repeated=0,new_actual_optimizer_updates=r['completed_steps']-parent['completed_steps'],
                 development_folds_reused=True,conditional_not_independent_training_noise=True)
        rows.append(raw);families.setdefault(family,[]).append(raw);last_context[family]=(path,r,curves)
    family_rows=[]
    for key,segments in sorted(families.items()):
        segments.sort(key=lambda x:x['completed_steps']);last=segments[-1];fold=last['fold'];controls=baseline[fold]
        delta={name:last['selected_metrics']['score']-controls[name]['score'] for name in ('actual_C063','actual_C063_W07_parent','actual_T2','historical_own_inner_selected_T2_or_forest')}
        family_rows.append(dict(family=key,fold=fold,new_segments=len(segments),completed_steps=last['completed_steps'],
                                selected_steps=last['selected_steps'],selected_metrics=last['selected_metrics'],latest_metrics=last['latest_metrics'],
                                matched_same_fold_own_inner_controls=controls,selected_combined_deltas=delta,
                                selected_iron_WMAPE_delta_vs_C063=last['selected_metrics']['wmape_iron']-controls['actual_C063']['wmape_iron'],
                                selected_Time_WMAPE_delta_vs_C063=last['selected_metrics']['wmape_time']-controls['actual_C063']['wmape_time'],
                                first14336_to_latest_combined_gain=sum(x['adjacent_latest_gain']['gain'] for x in segments),
                                actual_latest_gain_path=[{k:x[k] for k in ('previous_steps','completed_steps','adjacent_latest_gain')} for x in segments],
                                latest_to_best_score_gap=last['latest_minus_best_score']))
        path,r,_=last_context[key]
        # These original interfaces execute only provenance checks, no full FIT or
        # private export packet materialization. Their input is the actual RESULT.
        accepted=verifier.chosen_result(path,core_session)
        export_recipe=exporter.recipe_from_actual(path)
        require(accepted['steps']==r['steps']==export_recipe['fixed_steps'],'Actual sourcebridge selected point')
        bridge_checks.append(dict(family=key,source_result_sha256=sha(path),selected_steps=r['steps'],
                                  original_chosen_result_gate_passed=True,original_recipe_from_actual_passed=True,
                                  original_job_packet_sha256=accepted['job_packet_sha256'],
                                  direct_v2_RESULT_recipe_provenance_bridge_possible=True,
                                  full_train_performed=False,exporter_prepare_performed=False,
                                  full_submission_ready=False))
    # Actual known-tree replay only. Decisions are replayed from their recorded
    # segment feedback, never given scores for unexecuted future/structural arms.
    endstate=read(RUN/'STATE.json');events=endstate['events']
    actual_replay=[e for e in events if e['event'] in ('actual_continuation_started','actual_inner_checkpoint_feedback','actual_checkpoint_scientific_stop')]
    audit=dict(status='all_naturally_completed_V2_review' if (RUN/'COMPLETED.json').exists() and len(paths)==20 else 'completed_V2_segments_review_unfinished_direction_explicit',
               audit_source_sha256=sha(__file__),session_sha256=sha(RUN/'SESSION.json'),
               passed=True,completed_new_segments_audited=len(rows),completed_at_initial_snapshot=startstate['completed_segments'],
               completed_at_final_snapshot=endstate['completed_segments'],families=family_rows,all_segment_records=rows,
               source_curve_events_ID_latest_best_hashes_exact=True,full_optimizer_trajectories_retrained=False,
               inference_only_optimizer_updates=0,outer_truth_read=False,official_reward=False,
               actual_optimizer_updates_in_completed_audited_segments=sum(r['new_actual_optimizer_updates'] for r in rows),
               development_folds_reused=True,conditional_CI_not_noise_floor=True,
               unfinished_recorded_jobs=[key for key,row in endstate['jobs'].items() if row['completed_steps']<32768],
               phase_natural_completion_marker=(read(RUN/'COMPLETED.json') if (RUN/'COMPLETED.json').exists() else None),
               no_cap_extension=True,no_completed_training_repeat=True,
               actual_known_tree_replay=actual_replay,unknown_future_score_fabricated=False,
               elapsed_seconds=time.time()-started,
               findings=['The repaired controller uses actual adjacent/latest checkpoint loss differences rather than candidate-versus-parent residual variance.',
                         'Selected and latest inference are different states. Selected own-inner score is retained even when the last checkpoint deteriorates.',
                         'Conditional row-resampling bands reuse development labels and related folds; they are not training noise calibration or a noise floor.',
                         'Raw22 direct simultaneous Iron/Time scores must both be reported, and a small Time-only improvement must not be mislabelled combined official gain.'])
    write(HERE/'V2_PROGRESS_AUDIT.json',audit)
    bridge=dict(status='actual_read_only_provenance_bridge_checks_complete_not_exported',audit_sha256=sha(HERE/'V2_PROGRESS_AUDIT.json'),
                old_verification_source_sha256=sha(CORE/'verification.py'),old_full_export_source_sha256=sha(CORE/'full_export.py'),
                actual_zero_update_recipe_checks=bridge_checks,
                source_bridge_base_sources_identical=True,V2_state_format_is_not_old_controller_contract=True,
                direct_old_freeze_on_V2_run_forbidden=True,
                reason='Old freeze iterates only the supplied STATE.jobs. V2 contains four continuing directions, not the full eighteen-family incumbent set; blindly calling freeze on V2 run would discard fourteen real prior incumbents.',
                required_independent_bridge=['Verify old180 and V2actual source/result/job/hash/data identities then merge eighteen actual source references, replacing each of four continued families only with its own actual completed selected RESULT.',
                                             'Freeze own-inner selected graph/steps across the actual merged pool per fold, before any new blind outer truth is read. Keep selected provenance and V2allocation sourcehashes; do not synthesize STATE or mutate either frozen controller.',
                                             'For blind refit, execute unchanged base snapshot worker with fresh source-bound outer packet, target_steps=actual selected_steps, parent_checkpoint=None; no selection_y and no querytruth.',
                                             'For full export, original recipe_from_actual accepts these actual V2 RESULTs; an independent wrapper should bind V2 source/session/audit hashes in new metadata, then original exporter may prepare/train/verify only after root authorization and candidate selection.',
                                             'Retain actualC063 and historical forest/T2 own-inner comparisons separately. No outer/C063-test score controls epoch, mix, or allocation.'],
                full_train_performed=False,full_export_prepare_performed=False,full_export_ready_claimed=False,outer_worker_started=False,
                original_frozen_sources_changed=False,optimizer_updates=0)
    write(HERE/'V2_EXPORT_BRIDGE_PLAN.json',bridge)
    print(json.dumps(dict(passed=True,audited_new_segments=len(rows),status=audit['status'],families=[{k:r[k] for k in ('family','completed_steps','selected_steps','selected_metrics','selected_combined_deltas')} for r in family_rows],bridge_zero_update_checks=len(bridge_checks)),ensure_ascii=False))

if __name__=='__main__':
    try:audit()
    except Exception:
        import traceback
        write(HERE/'V2_PROGRESS_AUDIT_FAILED.json',dict(traceback=traceback.format_exc(),optimizer_updates=0,training_started=False));raise
