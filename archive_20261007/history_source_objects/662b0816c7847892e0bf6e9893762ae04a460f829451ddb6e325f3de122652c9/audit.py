"""Read-only explicit-cut provenance/state/replay audit, never optimizer/truth."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,copy,hashlib,json,math,pickle,sys,traceback
import psutil
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def need(v,m):
    if not v:raise ValueError(m)
def object_sha(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()
def save_new(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);need(not p.exists(),'Never overwrite an earlier independent receipt');p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def audit(manifest_path,out):
    process=psutil.Process(os.getpid());created=process.create_time()
    save_new(Path(out).with_name(Path(out).stem+'_DRIVER.json'),dict(identity=dict(pid=process.pid,created=created,exe=process.exe(),cmdline=process.cmdline()),manifest_path=str(manifest_path),audit_source_sha256=sha(__file__),query_truth_loaded=False,optimizer_updates=0,identity_saved_before_audit_work=True))
    manifest=read(manifest_path);root=Path(manifest['run_dir']);need(sha(manifest['SESSION_path'])==manifest['SESSION_sha256'],'Fixed SESSION bytes');s=read(manifest['SESSION_path'])
    need(not manifest.get('fresh_forward_points'),'Fresh forward needs a separately reviewed bounded adapter; default provenance audit performs none')
    need(sha(manifest['STATE_cut_path'])==manifest['STATE_cut_sha256'],'Captured immutable STATE bytes');state=read(manifest['STATE_cut_path']);need(manifest['completed_points']==state['completed_segments']==len(manifest['points']),'Captured point count')
    snapshot=Path(s['snapshot']).resolve();need(s['sources']==manifest['sources'],'Source manifest cut')
    for n,h in s['sources'].items():need(sha(snapshot/n)==h,'Frozen actual source '+n)
    sys.path.insert(0,str(snapshot));import adapter,model,policy,external_metric,resource_gate
    for n,mod in [('adapter.py',adapter),('model.py',model),('policy.py',policy),('external_metric.py',external_metric),('resource_gate.py',resource_gate)]:need(Path(mod.__file__).resolve()==snapshot/n,'Exact audit canonical module '+n)
    import torch
    torch.set_num_threads(1)
    # Actual frozen metric source gates its worker/source/artifacts/controls BEFORE np.load(truth).
    metric_source=(snapshot/'external_metric.py').read_text('utf-8');need(metric_source.index('controls=validate_controls(')<metric_source.index("truth=np.load(p['truth']"),'Source-bound control-before-truth order')
    need(s['policy_selection']==read(snapshot/'WARM_POLICY_SELECTION.json') and sha(snapshot/'WARM_POLICY_SELECTION.json')==s['policy_selection_sha256'],'Actual historical-rule runtime selection')
    replay={family:dict(base_job=row['base_job'],feedback=[],completed_steps=-1,rungs=row['rungs'],new_points=0,best_metrics=None,created_order=row['created_order'],seconds_per_step=1.) for family,row in state['jobs'].items()}
    events=state['events'];event_prefix={};results=[];event_banks={};curve_banks={};parent_checked={};initial_feedback=policy.fit_feedback(replay);initial_rows=copy.deepcopy(replay);policy_cuts={}
    need(events[0]['event']=='actual_own_inner_feedback_model_updated' and events[0]['feedback_model_sha256']==object_sha(initial_feedback),'Initial unknown-arm prior model exact; no historical outcome invention')
    for point in manifest['points']:
        for p,h in [('job_path','job_sha256'),('RESULT_path','RESULT_sha256'),('INNER_METRIC_path','INNER_METRIC_sha256'),('checkpoint_path','checkpoint_sha256'),('model_path','model_sha256'),('prediction_path','prediction_sha256'),('curve_path','curve_sha256'),('events_path','events_sha256'),('loss_path','loss_sha256')]:need(sha(point[p])==point[h],'Fixed artifact '+p)
        j=read(point['job_path']);r=read(point['RESULT_path']);m=read(point['INNER_METRIC_path']);family=point['family'];fold=j['fold'];done=j['target_steps'];base=j['warm_parent']['base_step']
        need(r['sources']==s['sources']==j['sources'] and r['data_sha256']==j['data_sha256'],'Actual source/data identity')
        need(r['config']==j['config'] and r['seed']==j['seed'] and r['fold']==fold and j['stage']=='inner','Actual configuration/fold/seed')
        need(r['base_RNC_step']==base and r['additional_MAE_steps']==r['completed_steps']==point['additional_MAE_steps']==done,'Declared base plus additional timeline')
        need(0<=done<=j['additional_budget']==s['additional_cap'] and not any('truth' in k or 'selection' in k for k in j),'Physical worker budget/schema')
        need(sha(j['data'])==j['data_sha256'],'Lawful blind data bytes');data=np.load(j['data'],allow_pickle=False);need(set(data.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Five-key physical schema')
        fit_ids=data['fit_ids'];query_ids=data['query_ids'];need(not(set(fit_ids)&set(query_ids)),'Actual roles disjoint');need(np.isnan(data['query_x'][:,23]).all(),'Parent Time physically absent')
        pk=pickle.loads(Path(point['checkpoint_path']).read_bytes());saved=pickle.loads(Path(point['model_path']).read_bytes());pm=pk['model']
        need(r['warm_parent']==j['warm_parent']==pm.parent_reference==saved.parent_reference,'Actual immutable RNC migration lineage')
        parent=j['warm_parent'];parent_key=parent['checkpoint_sha256']
        if parent_key not in parent_checked:
            need(sha(parent['source_result'])==parent['source_RESULT_sha256'] and sha(parent['checkpoint'])==parent_key and sha(parent['model'])==parent['model_sha256'],'Historical actual RNC parent artifacts')
            pr=read(parent['source_result']);need(pr['sources']==parent['sources'] and pr['completed_steps']==base and pr['data_sha256']==j['data_sha256'],'Original source/FIT/base counter')
            for n,h in parent['sources'].items():need(sha(Path(parent['source_snapshot'])/n)==h,'Unchanged historical RNC source '+n)
            parent_packet=adapter.load_parent_packet(parent['checkpoint']);need(parent_packet['parameter_sha256']==pr['latest_parameter_sha256'] and adapter.tree_hash(parent_packet['optimizer'])==parent_packet['optimizer_tree_sha256']==pr['optimizer_tree_sha256'] and adapter.tree_hash((parent_packet['numpy_rng'],parent_packet['torch_rng']))==parent_packet['rng_tree_sha256']==pr['rng_tree_sha256'],'Historical actual AdamW/RNG provenance')
            parent_checked[parent_key]=dict(parameter_sha256=pr['latest_parameter_sha256'],optimizer_tree_sha256=pr['optimizer_tree_sha256'],rng_tree_sha256=pr['rng_tree_sha256'])
        transition=pm.transition_receipt;pt=parent_checked[parent_key]
        need(transition['exact_parent_parameters_preprocessor_optimizer_RNG_preserved'] and not transition['optimizer_reset'] and transition['base_RNC_step']==base and transition['additional_MAE_steps']==0 and transition['parameter_sha256']==pt['parameter_sha256'] and transition['parent_optimizer_tree_sha256']==transition['optimizer_tree_sha256']==pt['optimizer_tree_sha256'] and transition['parent_rng_tree_sha256']==transition['rng_tree_sha256']==pt['rng_tree_sha256'],'Original risk transfer preserved actual parameters/AdamW/RNG')
        identity=dict(data_sha256=j['data_sha256'],sources=j['sources'],stage=j['stage'],fold=fold,config=j['config'],seed=j['seed'],warm_parent_RESULT_sha256=j['warm_parent']['source_RESULT_sha256'],base_RNC_step=base)
        need(pk['schema']==adapter.SCHEMA and pk['identity']==identity and pm.transition_identity==identity,'Strict new-risk checkpoint identity')
        need(pk['base_RNC_step']==pm.base_RNC_step==saved.base_RNC_step==base and pk['additional_MAE_steps']==pk['completed_steps']==pm.additional_MAE_steps==saved.additional_MAE_steps==done and pk['total_parameter_updates']==base+done,'Model/checkpoint counters')
        param=model.state_hash(pm.net.state_dict());need(param==model.state_hash(saved.net.state_dict())==pk['parameter_sha256']==r['latest_parameter_sha256'],'Saved trained parameter tensors exact')
        need(pm.pre.digest()==saved.pre.digest()==pk['preprocessing_sha256']==r['preprocessing_sha256'],'Saved FIT preprocessing state')
        need(adapter.tree_hash(pk['optimizer'])==pk['optimizer_tree_sha256']==r['optimizer_tree_sha256'],'Actual complete AdamW state hash');steps=adapter.optimizer_steps(pk['optimizer']);need(steps['min']==steps['max']==base+done,'Actual AdamW total updates')
        need(adapter.tree_hash((pk['numpy_rng'],pk['torch_rng']))==pk['rng_tree_sha256']==r['rng_tree_sha256'] and adapter.tree_hash(pm.rng.bit_generator.state)==adapter.tree_hash(pk['numpy_rng']),'Actual NumPy/Torch RNG state')
        need(np.array_equal(pm.fit_ids,fit_ids) and np.array_equal(pm.query_ids,query_ids) and np.array_equal(saved.memory_ids,pm.memory_ids),'Saved actual FIT/query roles')
        order=np.argsort(fit_ids,kind='stable');need(np.array_equal(pm.memory_ids,fit_ids[order]) and np.array_equal(pm.memory_x,data['fit_x'][order],equal_nan=True) and np.array_equal(pm.memory_y,data['fit_y'][order]) and adapter.tree_hash(pm.memory_target)==adapter.tree_hash(saved.memory_target),'Saved lawful same-FIT memory state')
        previous=event_prefix.get(family)
        if previous:
            need(j['parent_checkpoint']==previous['checkpoint_path'] and j['parent_checkpoint_sha256']==previous['checkpoint_sha256'],'Adjacent strict resume byte hash');need(done>previous['additional_MAE_steps'],'No completed prefix retrained')
        else:need(j.get('parent_checkpoint') is None and done==0,'Explicit original RNC migration only at point0')
        event_prefix[family]=point
        curves=read(point['curve_path']);bank=read(point['events_path']);need(len(bank)==done and curves[-1]['additional_MAE_steps']==done,'Completed FIT curve/event scope')
        if family in event_banks:need(bank[:len(event_banks[family])]==event_banks[family] and curves[:len(curve_banks[family])]==curve_banks[family],'Recorded event/curve prefixes exact across actual resume')
        event_banks[family]=bank;curve_banks[family]=curves
        need(pm.events==bank and pm.curves==curves and saved.events==bank and saved.curves==curves,'Saved models contain actual recorded trajectories; no reconstruction performed')
        for ix,e in enumerate(bank,1):
            need(e['additional_MAE_steps']==e['step']==ix and e['base_RNC_step']==base and e['total_parameter_updates']==base+ix and e['query_rows']==32 and e['support_query_IDs_disjoint'] and not e['support_gradient_stopped'],'Recorded FIT step counter and gradient/mask flags')
            need(e['support_rows']==(96 if j['config']['support_role']=='sampled96' else len(fit_ids)-32),'Declared support risk cardinality')
        pred=np.load(point['prediction_path'],allow_pickle=False);need(set(pred.files)=={'prediction','query_ids'} and np.array_equal(pred['query_ids'],query_ids) and np.array_equal(pred['prediction'][:,0],data['query_x'][:,22]),'Saved query IDs/old Iron exact')
        need(m['worker_RESULT_sha256']==point['RESULT_sha256'] and m['job_packet_sha256']==point['job_sha256'] and m['source_hashes']==s['sources'] and m['truth_packet_sha256']==s['plans'][fold]['metric_truth_sha256'],'Independent metric receipt binding; truth bytes not opened by audit')
        controls=external_metric.validate_controls(s['historical_source_refs'][fold],fold,query_ids);need(len(controls)==4 and len(m['matched_actual_controls'])==4 and m['worker_model_optimizer_not_updated'] and not m['outer_truth_opened'] and not m['official_feedback_used'],'Matched four actual controls passed before stored own-inner metrics')
        for c in m['matched_actual_controls']:
            ref=controls[c['kind']]['reference'];need(c['actual_source_RESULT_sha256']==ref['result_sha256'] and c['actual_same_fold_prediction_sha256']==ref['prediction_sha256'] and c['actual_IDs_exact'] and c['actual_frozen_sources_exact'],'Stored control metric bound to exact verified artifacts')
        losses=np.load(point['loss_path'],allow_pickle=False);need(np.array_equal(losses['query_ids'],query_ids),'Stored normalized loss actual roles');score=float(100-50*losses['normalized_loss'].mean(0).sum());need(abs(score-m['metrics']['score'])<1e-9,'Stored score agrees with stored losses; truth not recomputed')
        base_row=dict(state['jobs'][family]);row=replay.setdefault(family,dict(base_job=j,feedback=[],completed_steps=-1,rungs=base_row['rungs'],new_points=0,best_metrics=None,created_order=base_row['created_order']))
        if row.get('latest_loss') is not None:
            adjacent=policy.paired_band(losses['normalized_loss'],row['latest_loss']);vsbest=policy.paired_band(losses['normalized_loss'],row['best_loss']);row['feedback'].append(dict(previous_steps=row['completed_steps'],completed_steps=done,**adjacent,RESULT_sha256=point['RESULT_sha256'],INNER_METRIC_sha256=point['INNER_METRIC_sha256']))
            need(abs(adjacent['gain']-events[point['event_index']]['adjacent']['gain'])<1e-10 and abs(vsbest['gain']-events[point['event_index']]['vs_prior_best']['gain'])<1e-10,'Actual recorded adjacent versus prior-best feedback')
        else:adjacent=vsbest=None
        prior_done=row['completed_steps'];delta=done-prior_done
        if delta>0 and prior_done>=0:row['seconds_per_step']=r['elapsed_seconds']/delta
        row.update(completed_steps=done,latest_loss=losses['normalized_loss'],latest_metrics=m['metrics'],last_adjacent=adjacent,last_vs_prior_incumbent=vsbest,strongest_registered_own_inner_control=m['strongest_registered_own_inner_control'],new_points=row['new_points']+1)
        if row['best_metrics'] is None or m['metrics']['score']>row['best_metrics']['score']:row.update(best_metrics=m['metrics'],best_steps=done,best_loss=losses['normalized_loss'],best_source_result=point['RESULT_path'])
        model_feedback=policy.fit_feedback(replay);following=events[point['event_index']+1];need(following['event']=='actual_own_inner_feedback_model_updated' and following['feedback_model_sha256']==object_sha(model_feedback),'Actual post-point feedback model updated and hash-bound')
        decision_rows={family:{k:v for k,v in row.items() if k not in ('latest_loss','best_loss')} for family,row in replay.items()};policy_cuts[point['event_index']+1]=dict(rows=copy.deepcopy(decision_rows),feedback_model=model_feedback)
        results.append(dict(segment=point['segment'],fold=fold,arm=j['config']['support_role'],base_RNC_step=base,additional_MAE_steps=done,total_optimizer_updates=base+done,model_parameter_sha256=param,optimizer_tree_sha256=r['optimizer_tree_sha256'],rng_tree_sha256=r['rng_tree_sha256'],stored_owninner_metrics=m['metrics'],selected_best_steps=row['best_steps'],strict_resume_exact=True,source_artifact_roles_controls_verified=True,no_optimization_or_truth_read=True))
    dispatches=[]
    for ix,e in enumerate(events):
        if e['event']!='actual_geometry_rung_started':continue
        need(e['policy_selection_sha256']==s['policy_selection_sha256'],'Actual dispatch selected-rule hash')
        prior_model=next(v for v in reversed(events[:ix]) if v['event']=='actual_own_inner_feedback_model_updated');need(e['feedback_model_sha256']==prior_model['feedback_model_sha256'],'Actual dispatch used latest real feedback model hash')
        prior_ix=max([x for x in policy_cuts if x<ix],default=0);cut=policy_cuts.get(prior_ix,dict(rows=initial_rows,feedback_model=initial_feedback));row=cut['rows'][e['job']]
        priority=policy.priority(row,feedback_model=cut['feedback_model'],policy=s['policy_selection']);need(abs(priority-e['priority'])<=1e-10*max(1,abs(priority)),'Recorded dispatch actual feedback priority replays')
        # The frozen controller stores the identity in the worker's pre-work
        # DRIVER receipt, not in its dispatch event. Bind that real receipt;
        # its creation time is a conservative time-gate check, not an invented
        # exact timestamp for the earlier decision.
        actual_point=next(p for p in manifest['points'] if p['segment']==e['segment'])
        worker_driver_path=Path(actual_point['RESULT_path']).parent/'WORKER_DRIVER.json';worker_identity=read(worker_driver_path)
        require_args=worker_identity['cmdline'];need(Path(worker_identity['exe']).resolve()==Path(s['python']).resolve() if 'python' in s else Path(worker_identity['exe']).resolve()==Path(r'D:\python\python.exe').resolve(),'Saved own-worker Python identity')
        need(Path(require_args[-1]).resolve()==Path(actual_point['job_path']).resolve() and '--job' in require_args and Path(require_args[4]).resolve()==snapshot/'worker.py','Saved own-worker exact dispatch command')
        remaining=datetime.fromisoformat(s['deadline_iso']).timestamp()-worker_identity['created'];decision=policy.decide(row,remaining,policy=s['policy_selection'])
        need(decision['action']==e['decision']['action'] and decision['reason']==e['decision']['reason'] and decision.get('target_steps')==e['decision'].get('target_steps'),'Recorded dispatch continuation action replays')
        dispatches.append(dict(segment=e['segment'],family=e['job'],decision=e['decision'],priority=e['priority'],feedback_model_sha256=e['feedback_model_sha256'],actual_priority_and_continue_replayed=True,in_cut_feedback_complete=True,worker_identity_source=str(worker_driver_path),worker_identity_sha256=sha(worker_driver_path),remaining_seconds_at_saved_worker_creation=remaining,exact_decision_wall_clock_not_recorded=True))
    stops=[]
    for ix,e in enumerate(events):
        if e['event']!='actual_finite_stop':continue
        need(e['policy_selection_sha256']==s['policy_selection_sha256'],'Recorded stop source policy binding');prior_ix=max([x for x in policy_cuts if x<ix],default=0);cut=policy_cuts.get(prior_ix,dict(rows=initial_rows,feedback_model=initial_feedback));row=cut['rows'][e['job']]
        reason=e['decision']['reason'];administrative=reason in ('authorized_deadline_or_STOP','insufficient_remaining_wall_time')
        if not administrative:
            decision=policy.decide(row,1e12,policy=s['policy_selection']);need(decision['action']=='stop' and decision['reason']==reason,'Actual checkpoint or cap stop replays')
        stops.append(dict(family=e['job'],decision=e['decision'],checkpoint_or_cap_replayed=not administrative,administrative_wall_time_not_reconstructed_without_timestamp=administrative))
    receipt=dict(passed=True,schema='warm_fixed_cut_readonly_state_provenance_audit_v1',at_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(manifest_path),STATE_cut_sha256=manifest['STATE_cut_sha256'],SESSION_sha256=manifest['SESSION_sha256'],source_hashes=s['sources'],points_verified=len(results),records=results,actual_dispatches=dispatches,actual_stops=stops,fresh_saved_forward_points_verified=0,fresh_forward_not_performed=True,optimizer_updates=0,training_trajectory_reconstructed=False,truth_loaded=False,metrics_only_stored_receipts_and_normalized_loss_checked=True,gate_before_truth_basis='Exact frozen metric source order plus bound actual four-control and worker artifact receipts',conditional_development_reuse_not_independent_training_noise=True,cap_or_time_stop_not_sufficiency=True,finite_phase_completion_not_inferred_from_partial_cut=True,no_live_followup_wait_or_restart=True)
    save_new(out,receipt);return receipt
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);v=a.parse_args()
    try:r=audit(v.manifest,v.out);print(json.dumps(dict(passed=True,points_verified=r['points_verified'])))
    except Exception:save_new(Path(v.out).with_name(Path(v.out).stem+'_FAILED.json'),dict(traceback=traceback.format_exc(),optimizer_updates=0,query_truth_loaded=False));raise
