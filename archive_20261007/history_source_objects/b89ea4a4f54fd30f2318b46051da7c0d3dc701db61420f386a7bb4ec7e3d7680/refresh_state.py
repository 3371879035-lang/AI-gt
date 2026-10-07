"""Compact evidence-based status. Inspect only this task's recorded identities."""
import json,os
from datetime import datetime,timezone
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def alive(ident):
    try:
        p=psutil.Process(ident['pid'])
        if abs(p.create_time()-ident['created'])>.001:return False
        return p.exe().casefold()==ident['exe'].casefold() and p.cmdline()==ident['cmdline']
    except psutil.NoSuchProcess:return False
    except psutil.AccessDenied:return None
def main():
    state=read(ROOT/'CURRENT_STATE.json');state['updated_utc']=datetime.now(timezone.utc).isoformat()
    state['automation_id']='cpu-10-3-11';state['drivers']=[];lines={}
    for name,folder in [('deep_transformer',ROOT/'orchestration/deep_run'),('deep_continuation_v2',ROOT/'orchestration/deep_v2_run'),('deep_blind_first180',ROOT/'deep_transformer/blind_first180'),('history_mechanism',ROOT/'history_mechanism'),('history_crossfit',ROOT/'history_crossfit'),('history_crossfit_repair',ROOT/'history_crossfit_repair'),('matched_C063_control',ROOT/'baseline_recovery/matched_control'),('C063_composed_risk',ROOT/'baseline_recovery/composed_risk_v1'),('representation_recovery',ROOT/'representation_recovery_v1'),('representation_blind_transfer',ROOT/'representation_bridge_v1/blind_transfer_v1'),('context_association_risk',ROOT/'context_association_risk_v1'),('rank_geometry_recovery',ROOT/'rank_geometry_recovery_v1'),('warm_support_risk',ROOT/'warm_support_risk_v1'),('crossfit_geometry_transfer',ROOT/'crossfit_geometry_transfer_v1')]:
        if not folder.exists():continue
        line=dict(directory=str(folder))
        if (folder/'DRIVER.json').exists():
            ident=read(folder/'DRIVER.json');line['driver_alive']=alive(ident)
            state['drivers'].append(dict(line=name,identity=ident,alive=line['driver_alive']))
        for marker in ('COMPLETED.json','FINALIZATION_COMPLETED.json','FAILED.json','DRIVER_FAILED.json','AUDIT_COMPLETED.json'):
            if (folder/marker).exists():line[marker]=read(folder/marker)
        if (folder/'LIVE.json').exists():
            live=read(folder/'LIVE.json')
            running=live.get('running',live.get('active_workers',live.get('active',0)))
            count=len(running) if isinstance(running,(dict,list)) else running
            if isinstance(running,dict) and all(isinstance(v,dict) and 'pid' in v for v in running.values()):
                line['reported_active_workers']=count
                outcomes=[alive(v) for v in running.values()]
                count=sum(v is True for v in outcomes)
                line['unknown_recorded_worker_identities']=sum(v is None for v in outcomes)
            line.update(active_workers=count,
                completed_segments=live.get('completed_segments',live.get('completed')),latest_live_utc=live.get('at',live.get('updated')),
                cpu_percent=live.get('cpu_percent',live.get('CPU_percent')),free_gb=live.get('free_gb',live.get('free_RAM_GB')),
                actual_live_path=str(folder/'LIVE.json'))
            if isinstance(live.get('resources'),dict):
                line['cpu_percent']=live['resources'].get('cpu_percent',line['cpu_percent'])
                line['free_gb']=live['resources'].get('free_RAM_GiB',line['free_gb'])
            if live.get('registry_owner'):
                line['resource_registry_owner']=live['registry_owner']
        if name=='C063_composed_risk':
            line['training_scope']='strict_inner_teacher_cache_only'
            line['head_has_separate_runtime_and_state_below']=True
            line['cache_READY']=(folder/'READY.json').exists()
            line['planned_missing_teacher_jobs']=378
        if name=='representation_recovery':
            line['new_stateful_chains']=9
            line['completed_segments_include_initial_zero_checkpoints']=True
            line['worker_query_truth_physically_absent']=True
            line['own_inner_selection']='separate_metric_interpreter_only'
        if (folder/'COMPLETED.json').exists() or (folder/'FINALIZATION_COMPLETED.json').exists():
            reviewed=read(folder/'reviewed_jobs.json') if (folder/'reviewed_jobs.json').exists() else {}
            line['state']='finite_completed_root_reviewed' if reviewed.get('root_scientific_review_completed') else 'finite_completed_pending_root_review'
            # The completed cache has a shared LIVE alias for later head workers.
            # Record its own completed workers separately; inspect head below.
            line['active_workers']=0
            if line.get('resource_registry_owner'):
                line['reported_live_is_shared_resource_registry_not_completed_stage_work']=True
            if (folder/'FINALIZATION_COMPLETED.json').exists():line['preserved_failure_markers_are_historical']=True
            done=read(folder/'COMPLETED.json') if (folder/'COMPLETED.json').exists() else {}
            if 'completed_segments' in done:line['completed_segments']=done['completed_segments']
            if name=='C063_composed_risk':line['completed_segments']=done.get('completed',378)
            if name=='representation_blind_transfer':line.update(actual_blind_jobs=3,full_export_authorized=False,outer_feedback_to_controller=False)
            if 'teacher_jobs' in done:line['actual_completed_jobs']=sum(done.get(k,0) for k in ('teacher_jobs','inner_jobs','outer_jobs'))
        elif (folder/'FAILED.json').exists() or (folder/'DRIVER_FAILED.json').exists():
            line['state']='failure_marker_requires_cause_review'
            if name=='history_crossfit' and (ROOT/'history_crossfit_repair/FINALIZATION_COMPLETED.json').exists():
                line['state']='original_failure_preserved_resolved_by_independent_recovery'
                line['recovery']=str(ROOT/'history_crossfit_repair/FINALIZATION_COMPLETED.json')
        elif name=='deep_transformer':
            line['state']='actual_CPU_deep_training_active' if line.get('driver_alive') else 'inspect_recorded_driver_and_results'
            line['source']='D:/AI+钢铁/research/overnight_breakthrough_20261003/deep_transformer/SESSION.json'
            line['cold_minimum_observation_steps']=8192;line['maximum_steps']=32768
        else:
            if line.get('driver_alive'):line['state']='actual_CPU_training_active' if line.get('active_workers',0) else 'own_driver_active_inspect_queue_and_resources'
            elif (folder/'SESSION.json').exists() or (folder/'READY.json').exists():line['state']='source_and_engineering_prepared_waiting_root_launch'
            else:line['state']='source_implementation_or_checks_in_progress_not_training'
        lines[name]=line
    # Head optimization has its own source/runtime/driver; a completed teacher
    # cache must never make active head optimization look completed.
    head=ROOT/'baseline_recovery/composed_risk_v1/head_source/prepared_unlabelled_v2'
    item=dict(directory=str(head),state='head_source_checks_or_protocol_repair_not_training',active_workers=0)
    if (head/'HEAD_SESSION.json').exists():
        item['state']='head_prepared_frozen_waiting_root_launch'
        item['query_truth_physically_absent_from_worker']=True
    if (head/'HEAD_DRIVER.json').exists():
        ident=read(head/'HEAD_DRIVER.json');item['driver_alive']=alive(ident)
        state['drivers'].append(dict(line='C063_composed_head',identity=ident,alive=item['driver_alive']))
    if (head/'HEAD_LIVE.json').exists():
        live=read(head/'HEAD_LIVE.json');running=live.get('running',{})
        if isinstance(running,dict):
            identities=[v for v in running.values() if isinstance(v,dict) and 'pid' in v]
            outcomes=[alive(v) for v in identities]
            item['active_workers']=sum(v is True for v in outcomes)
            item['unknown_recorded_worker_identities']=sum(v is None for v in outcomes)
            item['reported_active_workers']=len(running)
        item['latest_live_epoch']=live.get('updated_epoch',live.get('at'))
        item['completed_jobs']=live.get('completed')
        item['queued_jobs']=live.get('queued')
        item['resources']=live.get('resources')
    for marker in ('HEAD_COMPLETED.json','HEAD_FAILED.json','HEAD_TRAINING_GATE.json'):
        if (head/marker).exists():item[marker]=read(head/marker)
    if 'HEAD_COMPLETED.json' in item:
        reviewed=read(head/'reviewed_jobs.json') if (head/'reviewed_jobs.json').exists() else {}
        item['state']='head_finite_completed_root_reviewed' if reviewed.get('root_scientific_review_completed') else 'head_finite_completed_pending_independent_audit_and_root_review'
    elif 'HEAD_FAILED.json' in item:item['state']='head_failure_requires_cause_review'
    elif item.get('driver_alive'):
        item['state']='head_training_active' if item['active_workers'] else 'head_driver_active_inspect_resource_queue_or_metric'
    lines['C063_composed_head']=item
    # Audits are read-only work, never model training. Inspect only known records.
    for name,folder in [('matched_C063_audit',ROOT/'baseline_recovery/matched_control/independent_audit')]:
        if not folder.exists():continue
        item=dict(directory=str(folder),model_training=False)
        for marker in ('AUDIT_DRIVER.json','AUDIT_COMPLETED.json','AUDIT_FAILED.json'):
            if (folder/marker).exists():item[marker]=read(folder/marker)
        if 'AUDIT_DRIVER.json' in item:item['audit_alive']=alive(item['AUDIT_DRIVER.json'])
        parent_review=read(folder.parent/'reviewed_jobs.json') if (folder.parent/'reviewed_jobs.json').exists() else {}
        item['state']=('independent_audit_and_root_review_completed' if parent_review.get('root_scientific_review_completed') else 'independent_audit_completed_pending_root_review') if 'AUDIT_COMPLETED.json' in item else 'audit_active' if item.get('audit_alive') else 'inspect_audit_records'
        lines[name]=item
    proposal=ROOT/'rank_geometry_recovery_v1/DEEP_DECODER_CAUSAL_PROPOSAL.json'
    if proposal.exists():
        dp=ROOT/'frozen_geometry_response_v1'
        response_line=dict(directory=str(dp),
            state='source_preparation_authorized_not_frozen',active_workers=0,model_training=False,
            proposal=str(proposal),prototype_sources_present=any(dp.glob('*.py')),
            actual_FIT_jobs_launched=False,new_algorithm_claimed=False,
            reason='Three fixed raw-Time learned kernels; historical local-linear estimator as a bounded decoder diagnostic only.')
        for gate in ('TESTS.json','ACTUAL_FIT_RESPONSE_GATE.json','PROTOCOL_SOURCE_REVIEW.json','ROOT_FREEZE_GATE.json'):
            if (dp/gate).exists():response_line[gate]=read(dp/gate).get('passed',False)
        if (dp/'SESSION.json').exists():response_line['state']='fixed_response_source_frozen_waiting_root_launch'
        if (dp/'DRIVER.json').exists():
            ident=read(dp/'DRIVER.json');response_line['driver_alive']=alive(ident)
            response_line['actual_FIT_jobs_launched']=True
            state['drivers'].append(dict(line='frozen_geometry_response',identity=ident,alive=response_line['driver_alive']))
        if (dp/'LIVE.json').exists():
            live=read(dp/'LIVE.json');outcomes=[alive(v) for v in live.get('running',{}).values()]
            response_line.update(active_workers=sum(v is True for v in outcomes),
                unknown_recorded_worker_identities=sum(v is None for v in outcomes),
                completed_pairs=live.get('completed'),queued_pairs=live.get('queued'))
        if (dp/'COMPLETED.json').exists():
            reviewed=read(dp/'reviewed_jobs.json') if (dp/'reviewed_jobs.json').exists() else {}
            response_line['state']='fixed_response_diagnostic_completed_root_reviewed' if reviewed.get('root_scientific_review_completed') else 'fixed_response_diagnostic_completed_pending_root_review'
            response_line['active_workers']=0
        elif (dp/'FAILED.json').exists():response_line['state']='fixed_response_protocol_failure_requires_review'
        elif (dp/'INCOMPLETE.json').exists():response_line['state']='fixed_response_diagnostic_incomplete_not_effectiveness_failure'
        elif response_line.get('driver_alive'):
            response_line['state']='fixed_response_FIT_solves_and_inference_active' if response_line['active_workers'] else 'fixed_response_driver_active_inspect_resource_queue_or_metric'
        lines['frozen_geometry_response']=response_line
    if (ROOT/'WARM_SUPPORT_PREPARATION.json').exists():
        prep=read(ROOT/'WARM_SUPPORT_PREPARATION.json')
        if not (ROOT/'warm_support_risk_v1/DRIVER.json').exists():
            lines['warm_support_risk']=dict(directory=str(ROOT/'warm_support_risk_v1'),
                state=prep['state'],model_training=False,active_workers=0,
                proposed_chains=prep['chains_proposed'],new_model_training_started=False)
    if (ROOT/'CROSSFIT_GEOMETRY_PREPARATION.json').exists():
        prep=read(ROOT/'CROSSFIT_GEOMETRY_PREPARATION.json')
        if not (ROOT/'crossfit_geometry_transfer_v1/DRIVER.json').exists():
            lines['crossfit_geometry_transfer']=dict(directory=str(ROOT/'crossfit_geometry_transfer_v1'),
                state=prep['state'],model_training=False,active_workers=0,
                planned_logical_chains=prep['planned_logical_chains'],planned_cold_encoders=prep['planned_cold_encoders'],
                new_algorithm_claimed=False,source_frozen=(ROOT/'crossfit_geometry_transfer_v1/SESSION.json').exists())
    state['lines']=lines
    if (ROOT/'crossfit_geometry_transfer_v1/DRIVER.json').exists():
        rs=read(ROOT/'crossfit_geometry_transfer_v1/SESSION.json')
        state['lines']['orchestration']=dict(state='actual_crossfit_geometry_checkpoint_dispatch_deployed',
            policy=rs['policy_selection']['selected_rule'],phase='crossfit_geometry_transfer_v1',
            policy_selection_sha256=rs['policy_selection_sha256'],actual_historical_points=99,
            actual_new_feedback_used_for_dispatch=True,history_replay_used_for_version_selection=True,
            primary_disjoint_decoder_only=True,self_decoder_control_not_reward=True,
            replay_terminal_uplift_claimed=False,full_DreamRSI_RRSI_replication=False,
            independent_training_noise_floor_calibrated=False)
    elif (ROOT/'warm_support_risk_v1/DRIVER.json').exists():
        rs=read(ROOT/'warm_support_risk_v1/SESSION.json')
        state['lines']['orchestration']=dict(state='actual_warm_support_checkpoint_dispatch_deployed',
            policy=rs['policy_selection']['selected_rule'],phase='warm_support_risk_v1',
            policy_selection_sha256=rs['policy_selection_sha256'],actual_historical_points=99,
            actual_new_feedback_used_for_dispatch=True,history_replay_used_for_version_selection=True,
            replay_terminal_uplift_claimed=False,full_DreamRSI_RRSI_replication=False,
            independent_training_noise_floor_calibrated=False)
    elif (ROOT/'rank_geometry_recovery_v1/DRIVER.json').exists():
        rs=read(ROOT/'rank_geometry_recovery_v1/SESSION.json')
        state['lines']['orchestration']=dict(state='actual_rank_geometry_checkpoint_dispatch_deployed',
            policy=rs['policy_selection']['selected_rule'],phase='rank_geometry_recovery_v1',
            policy_selection_sha256=rs['policy_selection_sha256'],actual_historical_points=99,
            actual_new_feedback_used_for_dispatch=True,history_replay_used_for_version_selection=True,
            replay_terminal_uplift_claimed=False,full_DreamRSI_RRSI_replication=False,
            independent_training_noise_floor_calibrated=False)
    else:
        state['lines']['orchestration']=dict(state='actual_next_wave_control_deployed',
            policy='actual_checkpoint_gain_v2' if (ROOT/'orchestration/deep_v2_run/DRIVER.json').exists() else 'depth_preserving_v1',
            history_replay_used_for_version_selection=True,
            full_DreamRSI_RRSI_replication=False,independent_training_noise_floor_calibrated=False)
    state['model_training_started']=any(d.get('active_workers',0)>0 and d.get('model_training',True) for d in lines.values())
    state['state']='actual_CPU_training_with_parallel_delivery_preparation' if state['model_training_started'] else lines['crossfit_geometry_transfer']['state'] if 'crossfit_geometry_transfer' in lines else lines['warm_support_risk']['state'] if 'warm_support_risk' in lines else lines['frozen_geometry_response']['state'] if 'frozen_geometry_response' in lines else 'inspect_latest_outputs'
    state['new_official_score_obtained']=False
    ready=list((ROOT/'deep_transformer/full_builds').glob('*/READY_SUBMISSION.json')) if (ROOT/'deep_transformer/full_builds').exists() else []
    state['ready_submission_receipts']=[str(p) for p in ready]
    state['new_candidate_ready']=bool(ready)
    state['c063_source_recovery']=str(ROOT/'baseline_recovery/C063_SOURCE_RECOVERY.json')
    temp=ROOT/'CURRENT_STATE.json.tmp';temp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for attempt in range(6):
        try:os.replace(temp,ROOT/'CURRENT_STATE.json');break
        except PermissionError:
            if attempt==5:raise
            __import__('time').sleep(.05)
    print(json.dumps(dict(state=state['state'],lines={k:{a:v for a,v in d.items() if a in ('state','driver_alive','active_workers','completed_segments','cpu_percent','free_gb')} for k,d in lines.items()}),ensure_ascii=False))
if __name__=='__main__':main()
