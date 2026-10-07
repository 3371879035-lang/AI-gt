"""Read-only fixed-cut dual-state, artifact, optional forward and policy audit.

No optimizer creation/calls, training advance, external target NPZ load or live
follow-up. Stored trajectories are compared, never independently retrained.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,copy,hashlib,json,pickle,sys,time,traceback
import numpy as np
import psutil
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def need(v,m):
    if not v:raise ValueError(m)
def object_sha(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()
def save_new(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);need(not p.exists(),'Never overwrite an independent receipt');p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def load_arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def audit(manifest_path,out):
    own=psutil.Process(os.getpid());created=own.create_time()
    save_new(Path(out).with_name(Path(out).stem+'_DRIVER.json'),dict(identity=dict(pid=own.pid,created=created,exe=own.exe(),cmdline=own.cmdline()),identity_saved_before_audit_work=True,audit_source_sha256=sha(__file__),manifest_path=str(manifest_path),query_truth_loaded=False,optimizer_updates=0))
    manifest=read(manifest_path);need(sha(manifest['SESSION_path'])==manifest['SESSION_sha256'],'Captured SESSION bytes');s=read(manifest['SESSION_path']);snapshot=Path(s['snapshot']).resolve()
    need(sha(manifest['STATE_cut_path'])==manifest['STATE_cut_sha256'],'Immutable STATE cut');state=read(manifest['STATE_cut_path']);need(manifest['completed_points']==state['completed_segments']==len(manifest['points']),'Fixed completed point count')
    for name,h in s['sources'].items():need(sha(snapshot/name)==h,'Exact frozen source '+name)
    need(s['sources']==manifest['sources'],'Source manifest cut');sys.path.insert(0,str(snapshot))
    import adapter,canonical_adapter,model,policy,external_metric,torch
    torch.set_num_threads(1)
    for name,module in [('adapter.py',adapter),('canonical_adapter.py',canonical_adapter),('model.py',model),('policy.py',policy),('external_metric.py',external_metric)]:need(Path(module.__file__).resolve()==snapshot/name,'No shadowed canonical pickle/module '+name)
    need(s['policy_selection']==read(snapshot/'CROSSFIT_POLICY_SELECTION.json') and sha(snapshot/'CROSSFIT_POLICY_SELECTION.json')==s['policy_selection_sha256'],'Actual inherited selected rule runtime binding')
    ms=(snapshot/'external_metric.py').read_text('utf-8');need(ms.index('controls=validate_controls(')<ms.index("truth=np.load(p['truth']"),'Frozen actual-control-before-truth metric order')
    forwards=set(manifest['fresh_forward_points']);need(forwards<=set(p['segment'] for p in manifest['points']),'Forward only captured completed point selection')
    replay={family:dict(base_job=r['base_job'],feedback=[],completed_steps=-1,rungs=r['rungs'],new_points=0,best_metrics=None,created_order=r['created_order'],seconds_per_step=r.get('base_seconds_per_step',None) or None) for family,r in state['jobs'].items()}
    # Original initial per-step cost comes from the bound actual FIT gate,
    # not the endpoint row's later observed wall-time.
    cost_path=Path(manifest['run_dir'])/'ACTUAL_FIT_GATE.json';need(sha(cost_path)==s['policy_selection']['actual_FIT_gate_sha256'],'Initial real cost source binding')
    cost=read(cost_path)['conservative_seconds_per_logical_update']
    for row in replay.values():row['seconds_per_step']=cost
    initial=policy.fit_feedback(replay);initial_rows=copy.deepcopy(replay);cuts={};records=[];prefixes={};events=state['events']
    need(events[0]['event']=='actual_own_inner_feedback_model_updated' and events[0]['feedback_model_sha256']==object_sha(initial),'Initial unknown-kind prior exactly reproduced without manufactured results')
    for point in manifest['points']:
        for key,hkey in [('job_path','job_sha256'),('RESULT_path','RESULT_sha256'),('INNER_METRIC_path','INNER_METRIC_sha256'),('checkpoint_path','checkpoint_sha256'),('model_path','model_sha256'),('prediction_path','prediction_sha256'),('curve_path','curve_sha256'),('events_path','events_sha256'),('loss_path','loss_sha256')]:need(sha(point[key])==point[hkey],'Fixed completed artifact '+key)
        j=read(point['job_path']);r=read(point['RESULT_path']);m=read(point['INNER_METRIC_path']);family=point['family'];done=j['target_steps']
        need(j['stage']==r['stage']=='inner' and j['fold']==r['fold'] and j['config']==r['config'] and j['seed']==r['seed'] and r['sources']==j['sources']==s['sources'],'Actual fold/source/graph/seed')
        need(j['data_sha256']==r['data_sha256']==sha(j['data']) and not any('truth' in k or 'selection' in k for k in j),'Physical input identity and missing query truth fields')
        need(0<=done<=j['encoder_budget']==s['encoder_cap']==8192 and r['completed_steps']==r['per_encoder_steps']==done and r['total_encoder_optimizer_updates']==2*done,'Two real encoder update counters')
        d=load_arrays(j['data']);need(set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(d['fit_ids'])&set(d['query_ids'])),'Actual physical five-key FIT/query roles')
        need(np.isnan(d['fit_x'][:,23]).all() and np.isnan(d['query_x'][:,23]).all(),'Raw Time absent parent slot')
        pk=pickle.loads(Path(point['checkpoint_path']).read_bytes());pm=pk['model'];saved=pickle.loads(Path(point['model_path']).read_bytes())
        identity=dict(data_sha256=j['data_sha256'],sources=j['sources'],stage=j['stage'],fold=j['fold'],config=j['config'],seed=j['seed'])
        need(type(pm) is adapter.Model and type(saved) is adapter.Model and pk['schema']==adapter.SCHEMA and pk['identity']==pm.identity==saved.identity==identity,'Source-bound cold paired class and resume identity')
        need(pm.seed==saved.seed==j['seed'] and pm.config==saved.config==j['config'],'Actual pair configuration/seed')
        summary=pm.state_summary();need(summary==saved.state_summary()==pk['state_summary']==r['state_summary'],'Both saved networks/AdamW/RNG/roles summaries exact')
        for key,rkey in [('parameter_sha256','latest_parameter_sha256'),('preprocessing_sha256','preprocessing_sha256'),('optimizer_tree_sha256','optimizer_tree_sha256'),('rng_tree_sha256','rng_tree_sha256'),('role_partition_sha256','role_partition_sha256')]:need(summary[key]==r[rkey]==pk[key],'Saved complete actual state hash '+key)
        need(pm.completed_steps==pk['completed_steps']==done and pm.total_optimizer_updates==pk['total_optimizer_updates']==2*done,'Model/capsule exact dual step budget')
        need(np.array_equal(pm.fit_ids,d['fit_ids']) and np.array_equal(pm.query_ids,d['query_ids']) and np.array_equal(pm.fit_x,np.asarray(d['fit_x'],float),equal_nan=True) and np.array_equal(pm.fit_y,np.asarray(d['fit_y'],float)),'Pair lawful real FIT/query data exactly stored')
        a,e,unused=adapter.partition(d['fit_ids'],j['seed']);need(all(np.array_equal(left,right) for left,right in zip(pm.role_indices,[a,e])) and np.array_equal(pm.dropped_indices,unused),'Actual label-blind equal-size partition')
        need(len(a)==len(e) and len(unused)==len(d['fit_ids'])%2 and not(set(pm.role_ids[0])&set(pm.role_ids[1])),'Equal roles and explicit unused odd row')
        for b,ix in enumerate((a,e)):
            enc=pm.encoders[b];bp=pm.branch_packets[b];other=pm.role_ids[1-b];x=np.asarray(d['fit_x'],float)[ix];y=np.asarray(d['fit_y'],float)[ix];order=np.argsort(d['fit_ids'][ix],kind='stable')
            need(bp['identity']==pm._branch_identity(b) and bp['schema']==canonical_adapter.SCHEMA and bp['completed_steps']==enc.completed_steps==done,'Both individual role capsule identities/counters')
            need(np.array_equal(enc.fit_ids,d['fit_ids'][ix]) and np.array_equal(enc.query_ids,d['query_ids']) and np.array_equal(enc.memory_ids,d['fit_ids'][ix][order]) and not(set(enc.memory_ids)&set(other)),'Role own encoder actual memory; opposite labels absent')
            need(np.array_equal(enc.memory_x,x[order],equal_nan=True) and np.array_equal(enc.memory_y,y[order]) and np.array_equal(enc.unit,y.mean(0)),'Own role feature/label memory and unit')
            scale=x[:,:21].std(0);scale=np.where(scale<1e-8,1.,scale)
            need(np.array_equal(enc.pre.center,x[:,:21].mean(0)) and np.array_equal(enc.pre.scale,scale) and enc.pre.categories==sorted(np.unique(x[:,21]).tolist()),'Own role preprocessing statistics; no other-role initialization')
            expected=torch.tensor(y[order,1:2]/enc.unit[1],dtype=torch.float32);need(torch.equal(enc.memory_target,expected),'Own role literal target normalization')
            need(model.state_hash(enc.net.state_dict())==bp['parameter_sha256']==model.state_hash(bp['model'].net.state_dict()) and enc.pre.digest()==bp['preprocessing_sha256'],'Individual real network/preprocessor hashes')
            need(canonical_adapter.tree_hash(bp['optimizer'])==bp['optimizer_tree_sha256'] and canonical_adapter.tree_hash((bp['numpy_rng'],bp['torch_rng']))==bp['rng_tree_sha256'],'Individual full AdamW/RNG states')
            if done:
                steps=[int(v['step'].item()) for v in bp['optimizer']['state'].values()];need(steps and min(steps)==max(steps)==done,'Both actual cold AdamW update counters')
            else:need(not bp['optimizer']['state'],'Both cold zero-state optimizers have no inherited moments')
        curves=read(point['curve_path']);bank=read(point['events_path']);need(pm.curves==saved.curves==curves and pm.events==saved.events==bank and len(bank)==done and curves[-1]['completed_steps']==done,'Recorded paired state/event/curve banks exact, not retrained')
        if family in prefixes:
            prior=prefixes[family];need(j['parent_checkpoint']==prior['checkpoint_path'] and j['parent_checkpoint_sha256']==prior['checkpoint_sha256'] and done>prior['per_encoder_steps'],'Strict adjacent actual pair resume, no prefix repeat')
            need(bank[:len(prior['bank'])]==prior['bank'] and curves[:len(prior['curves'])]==prior['curves'],'Recorded resume trajectory prefix exact')
        else:need(j.get('parent_checkpoint') is None and done==0,'Initial point is cold zero, not label-seen old RNC')
        for ix,ev in enumerate(bank,1):
            need(ev['step']==ix and ev['total_optimizer_updates']==2*ix and ev['other_role_targets_absent_each_encoder'] and len(ev['branch_events'])==2,'Actual paired event counters/roles')
            for b,v in enumerate(ev['branch_events']):need(v==pm.encoders[b].events[ix-1] and v['step']==ix and v['FIT_only'] and v['support_query_IDs_disjoint'],'Actual two branch FIT event provenance')
        prefixes[family]=dict(point,bank=bank,curves=curves)
        pred=load_arrays(point['prediction_path']);need(set(pred)=={'prediction','prediction_self','query_ids'} and np.array_equal(pred['query_ids'],d['query_ids']),'Saved branch outputs actual query IDs')
        for name in ('prediction','prediction_self'):need(pred[name].shape==(len(d['query_ids']),2) and np.isfinite(pred[name]).all() and (pred[name]>0).all() and np.array_equal(pred[name][:,0],d['query_x'][:,22]),'Saved finite physical outputs/oldIron '+name)
        forward=None
        if point['segment'] in forwards:
            before=saved.state_summary();started=time.perf_counter();actual=saved.predict_branches(d['query_x'],d['query_ids']);elapsed=time.perf_counter()-started
            need(np.array_equal(actual['disjoint'],pred['prediction']) and np.array_equal(actual['self'],pred['prediction_self']),'Fresh saved paired model same-batch inference exact')
            need(saved.state_summary()==before,'Fresh no_grad prediction leaves network/pre/AdamW/RNG/role state unchanged')
            forward=dict(same_batch_once=True,branches=2,rows=len(d['query_ids']),elapsed_seconds=elapsed,exact=True)
        need(m['worker_RESULT_sha256']==point['RESULT_sha256'] and m['job_packet_sha256']==point['job_sha256'] and m['source_hashes']==s['sources'] and m['truth_packet_sha256']==s['plans'][j['fold']]['metric_truth_sha256'],'Stored external receipt binding; target file values not opened')
        need(m['prediction_branch']=='fixed_disjoint_role_swap_average' and not m['self_branch_used_for_reward'] and m['worker_model_optimizer_not_updated'] and not m['outer_truth_opened'],'Only fixed disjoint owns external reward')
        controls=external_metric.validate_controls(s['historical_source_refs'][j['fold']],j['fold'],d['query_ids']);need(len(controls)==len(m['matched_actual_controls'])==4,'Actual stored four controls source/model/prediction/IDs')
        for c in m['matched_actual_controls']:
            ref=controls[c['kind']]['reference'];need(c['actual_source_RESULT_sha256']==ref['result_sha256'] and c['actual_same_fold_prediction_sha256']==ref['prediction_sha256'] and c['actual_IDs_exact'] and c['actual_frozen_sources_exact'],'Source-bound stored strong control metrics')
        losses=load_arrays(point['loss_path']);need(np.array_equal(losses['query_ids'],d['query_ids']),'Stored same-ID external normalized loss')
        for key,metrics in [('normalized_loss',m['metrics']),('self_normalized_loss',m['paired_self_metrics'])]:need(abs(100-50*losses[key].mean(0).sum()-metrics['score'])<1e-9,'Stored branch score versus stored normalized loss; no target rerun')
        row=replay[family];adjacent=vsbest=None
        if row.get('latest_loss') is not None:
            adjacent=policy.paired_band(losses['normalized_loss'],row['latest_loss']);vsbest=policy.paired_band(losses['normalized_loss'],row['best_loss']);row['feedback'].append(dict(previous_steps=row['completed_steps'],completed_steps=done,**adjacent,RESULT_sha256=point['RESULT_sha256'],INNER_METRIC_sha256=point['INNER_METRIC_sha256']))
            need(adjacent==events[point['event_index']]['adjacent'] and vsbest==events[point['event_index']]['vs_prior_best'],'Actual recorded checkpoint intervals exactly reproduced from saved losses')
        previous=row['completed_steps'];delta=done-previous
        if delta>0 and previous>=0:row['seconds_per_step']=r['elapsed_seconds']/delta
        row.update(completed_steps=done,latest_loss=losses['normalized_loss'],latest_metrics=m['metrics'],last_adjacent=adjacent,last_vs_prior_incumbent=vsbest,strongest_registered_own_inner_control=m['strongest_registered_own_inner_control'],new_points=row['new_points']+1)
        if row['best_metrics'] is None or m['metrics']['score']>row['best_metrics']['score']:row.update(best_metrics=m['metrics'],best_steps=done,best_loss=losses['normalized_loss'],best_source_result=point['RESULT_path'])
        feedback=policy.fit_feedback(replay);following=events[point['event_index']+1];need(following['event']=='actual_own_inner_feedback_model_updated' and following['feedback_model_sha256']==object_sha(feedback),'Every actual disjoint metric updates feedback model exact')
        cuts[point['event_index']+1]=dict(rows=copy.deepcopy({k:{n:v for n,v in r.items() if n not in ('latest_loss','best_loss')} for k,r in replay.items()}),feedback_model=feedback)
        records.append(dict(segment=point['segment'],fold=j['fold'],per_encoder_steps=done,total_encoder_optimizer_updates=2*done,state_summary=summary,stored_primary_metrics=m['metrics'],stored_paired_self_metrics=m['paired_self_metrics'],best_disjoint_steps=row['best_steps'],fresh_saved_forward=forward,artifact_dual_state_roles_controls_exact=True,optimizer_updates=0,query_truth_loaded=False))
    dispatches=[]
    for item in manifest['dispatches']:
        need(sha(item['job_path'])==item['job_sha256'],'Captured actual dispatch job bytes');ix=item['event_index'];e=events[ix];prior=max([n for n in cuts if n<ix],default=0);cut=cuts.get(prior,dict(rows=initial_rows,feedback_model=initial));row=cut['rows'][e['job']]
        need(e['policy_selection_sha256']==s['policy_selection_sha256'] and e['feedback_model_sha256']==object_sha(cut['feedback_model']),'Actual dispatch uses latest source-bound real feedback')
        priority=policy.priority(row,cut['feedback_model'],s['policy_selection']);need(abs(priority-e['priority'])<1e-10*max(1,abs(priority)),'Actual finite Bayesian priority replays')
        decision=policy.decide(row,1e12,s['policy_selection']);need(decision['action']==e['decision']['action'] and decision['reason']==e['decision']['reason'] and decision.get('target_steps')==e['decision'].get('target_steps'),'Scientific continuation reason replays; exact prior wallclock not invented')
        j=read(item['job_path']);need(j['target_steps']==e['decision']['target_steps'] and j.get('parent_checkpoint_sha256')==e['parent_checkpoint_sha256'],'Actual dispatch immutable step and resume source')
        ident=e['identity'];need(Path(ident['exe']).resolve()==Path(r'D:\python\python.exe').resolve() and Path(ident['cmdline'][-1]).resolve()==Path(item['job_path']).resolve() and Path(ident['cmdline'][4]).resolve()==snapshot/'worker.py','Saved only-own dispatch identity command')
        dispatches.append(dict(segment=e['segment'],job=item['family'],priority=e['priority'],decision=e['decision'],identity=ident,feedback_model_sha256=e['feedback_model_sha256'],scientific_action_and_priority_replayed=True,time_admission_source_bound_not_exact_decision_wallclock_rebuilt=True,completed_feedback_in_cut=e['segment'] in {p['segment'] for p in manifest['points']}))
    stops=[]
    for ix,e in enumerate(events):
        if e['event']!='actual_finite_stop':continue
        prior=max([n for n in cuts if n<ix],default=0);cut=cuts.get(prior,dict(rows=initial_rows,feedback_model=initial));administrative=e['decision']['reason'] in ('authorized_deadline_or_STOP','insufficient_remaining_wall_time')
        need(e['policy_selection_sha256']==s['policy_selection_sha256'],'Actual stop selected source rule')
        if not administrative:
            d=policy.decide(cut['rows'][e['job']],1e12,s['policy_selection']);need(d['action']=='stop' and d['reason']==e['decision']['reason'],'Actual checkpoint/cap stop replays')
        stops.append(dict(family=e['job'],decision=e['decision'],checkpoint_or_cap_replayed=not administrative,administrative_walltime_not_reconstructed=administrative))
    result=dict(passed=True,schema='crossfit_role_fixed_cut_readonly_audit_v1',at_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(manifest_path),STATE_cut_sha256=manifest['STATE_cut_sha256'],SESSION_sha256=manifest['SESSION_sha256'],source_hashes=s['sources'],points_verified=len(records),records=records,actual_dispatches=dispatches,actual_stops=stops,fresh_saved_forward_points_verified=len(forwards),fresh_saved_forward_elapsed_seconds=sum((r['fresh_saved_forward'] or {}).get('elapsed_seconds',0.) for r in records),optimizer_updates=0,training_trajectory_reconstructed=False,query_truth_loaded=False,owninner_target_values_loaded=False,metrics_only_stored_receipts_and_normalized_loss_checked=True,lawful_FIT_memory_labels_loaded_for_state_equality_only=True,terminal_matching_cut=manifest['terminal_matching_cut'],conditional_reused_development_rows_not_independent_training_noise=True,cap_time_or_partial_cut_not_training_sufficiency=True,no_unknown_policy_outcomes_fabricated=True,no_live_followup_or_restart=True)
    save_new(out,result);return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);v=a.parse_args()
    try:r=audit(v.manifest,v.out);print(json.dumps(dict(passed=True,points=r['points_verified'],fresh_saved_forward_points=r['fresh_saved_forward_points_verified'])))
    except Exception:save_new(Path(v.out).with_name(Path(v.out).stem+'_FAILED.json'),dict(traceback=traceback.format_exc(),optimizer_updates=0,query_truth_loaded=False));raise
