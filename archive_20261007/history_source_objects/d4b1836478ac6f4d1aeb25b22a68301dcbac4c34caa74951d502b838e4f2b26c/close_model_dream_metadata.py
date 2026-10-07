"""Bind actual root closure and separate human diagnostic exception; metadata only."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json, sys
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
STUDY=TASK/'model_dream_cycle_v1'
CLOSE=STUDY/'reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json'
CLOSE_SHA='2c8907b9a1aba8c6570a5fe44b0db268a6fbe5c561a899cd4d19c53ed15c34b1'
FULL=STUDY/'reviews/ROOT_LIVE_SNAPSHOT_000166_REVIEW.json'
FULL_SHA='0551b451e622a42e896282c2b319d095cd6aca0a66a5074a4f25715e896e4d3d'
PARTIAL=STUDY/'reviews/ROOT_LIVE_SNAPSHOT_000119_REVIEW.json'
PARTIAL_SHA='112bdec5eabec386b85a8aea38f2f5dfadf94ef5f327bde6f5cc193208e2925b'
def digest(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write_new(p,d):
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
if sys.executable.lower()!=r'D:\python\python.exe'.lower() or not sys.flags.utf8_mode or not sys.flags.dont_write_bytecode:raise ValueError('Dpython -X utf8 -B only')
if digest(CLOSE)!=CLOSE_SHA or digest(FULL)!=FULL_SHA or digest(PARTIAL)!=PARTIAL_SHA:raise ValueError('Actual root reviews differ')
closed=read(CLOSE);freeze_path=STUDY/'FREEZE_v3.json';freeze=read(freeze_path)
if closed['status']!='complete_saved_audited_root_closed_no_promotion' or closed['actual_complete_segments']!=16 or closed['actual_research_AdamW_updates']!=102000 or closed['actual_saved_checkpoint_audits']!=43:raise ValueError('Actual complete accounting required')
if digest(freeze_path)!=closed['source_freeze_sha256'] or freeze['max_workers']!=8 or freeze['threads_per_worker']!=2:raise ValueError('Actual frozen cap8/thread2 required')
preserved=[freeze_path,CLOSE,FULL,PARTIAL,STUDY/'cuda_engineering_receipts_v1/CUDA_GATE_FAILED.json',STUDY/'cuda_engineering_receipts_v2/CUDA_GATE.json',HERE.parent/'cold_sam_recovery_guard_v1/STATE.json',HERE.parent/'cold_sam_v1/STATE.json',HERE.parent/'cold_sam_v1/FREEZE.json']
before={str(p):digest(p) for p in preserved};timestamp=datetime.now(timezone.utc).isoformat()
directive=TASK/'USER_DIAGNOSTIC_SUBMISSION_EXCEPTION_20261003.json'
write_new(directive,dict(schema='human_requested_single_diagnostic_submission_exception_v1',recorded_at_utc=timestamp,
    instruction_origin='Direct human request reported by root: one diagnostic official submission even without proven gain to diagnose root cause.',
    maximum_diagnostic_candidates=1,weak_candidate_allowed_for_diagnosis_only=True,promotion_or_gain_inferred=False,
    status='isolated_diagnostic_export_preparing_no_actual_export_or_upload_proof_in_this_directive',
    automatic_competition_upload=False,official_submission_in_flight_claimed=False,
    official_scalar_allowed_usage='Diagnose evaluation direction/root cause and inform later declared research hypotheses.',
    official_scalar_for_epoch_checkpoint_or_online_policy_reward=False,official_scalar_for_label_inversion_or_test_label_inference=False,
    candidate_recipe_and_checkpoint_frozen_before_official_feedback=True,existing_source_capsule_freeze_gate_history_unchanged=True,
    diagnostic_export_owner='cold_source_static_guard',next_substantial_source_proposal_owner='gpu_next_structure_scout',
    next_research_started=False,root_closed_source_history=dict(path=str(CLOSE),sha256=CLOSE_SHA),
    external_weights_data_API_or_training_on_query_truth_authorized=False))
for name in ('CURRENT_STATE.json','SETTINGS.json'):
    path=TASK/name;v=read(path)
    if v['active_phase']!='model_dream_cycle_v1':raise ValueError('Another active phase exists')
    write_new(HERE/('PRE_ROOT_MODEL_DREAM_CLOSED_'+name),v)
    v.update(active_phase_status=closed['status'],status_authority=str(CLOSE),status_authority_sha256=CLOSE_SHA,
        status_authority_sha256_scope='Immutable root scientific closure file',live_state_authority=str(CLOSE),
        latest_root_completed_curve_review=str(CLOSE),latest_root_completed_curve_review_sha256=CLOSE_SHA,
        active_phase_root_complete_snapshot_review=str(FULL),active_phase_root_complete_snapshot_review_sha256=FULL_SHA,
        historical_root_partial_snapshot_000119_review=str(PARTIAL),historical_root_partial_snapshot_000119_review_sha256=PARTIAL_SHA,
        active_phase_root_scientific_review_pending=False,active_phase_root_scientific_review_closed=True,
        whole_phase_root_review_closed=True,whole_phase_audit_completed=True,whole_phase_saved_checkpoints_audited=43,
        active_phase_actual_research_AdamW_updates=102000,active_phase_actual_research_backward_calls=102000,
        active_phase_completed_research_updates_at_snapshot=102000,active_phase_audited_segments=16,
        active_phase_saved_audit_completed_count_at_snapshot=43,active_phase_saved_audit_target_count=43,
        active_phase_native_launch_events=16,active_phase_initial_cold_chain_native_launch_count=9,
        active_phase_dynamic_policy_stops=6,active_phase_administrative_caps=3,active_phase_scheduler_held_slots=0,
        current_worker_count=0,current_queued_count=0,active_phase_worker_count_at_snapshot=0,active_phase_queued_count_at_snapshot=0,
        current_worker_count_authority='All16 completion/audit receipts consumed; owncontroller absent; root scientific closure',
        GPU_research_training_currently_active=False,GPU_port_is_implemented_and_training=False,
        remote_project='/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1',max_gpu_workers=8,cpu_threads_each_gpu_worker=2,
        resource_cap_is_frozen_limit_not_current_worker_count=True,fixed_total_research_updates=None,
        actual_closed_total_research_updates=102000,frozen_maximum_update_budget=180000,fixed_minimum_nine_chain_updates=54000,
        primary_endpoint_step=None,secondary_endpoint_step=None,current_protocol_has_adaptive_fixed_segments=True,
        active_phase_closed_normal_restart=False,promotion=False,qualified_new_score_improvements=0,official_score_claimed=False,
        latest_user_diagnostic_submission_directive=str(directive),latest_user_diagnostic_submission_directive_sha256=digest(directive),
        diagnostic_candidate_preparing_not_exported_or_submitted=True,diagnostic_submission_in_flight=False,automatic_competition_upload=False,
        next_phase_status='independent_next_source_proposal_parallel_to_single_diagnostic_export',
        next_phase_selection_origin='independent_model_from_closed_history_and_primary_sources',next_phase_GPU_research_running_claimed=False,
        next_pipeline_name=None,next_pipeline_GPU_research_training_active=False,next_pipeline_GPU_training_active=False,
        next_pipeline_root_final_source_review_in_progress=False,next_pipeline_root_freeze_pending=False,
        next_pipeline_engineering_in_progress=False,next_pipeline_status='next_source_unselected_no_training',metadata_updated_at_utc=timestamp)
    pending=path.with_name(path.name+'.root_model_dream_closed_pending');write_new(pending,v);pending.replace(path)
supervisor=TASK/'SUPERVISOR.txt';old=supervisor.read_text(encoding='utf-8')
(HERE/'PRE_ROOT_MODEL_DREAM_CLOSED_SUPERVISOR.txt').write_text(old,encoding='utf-8')
header=(f'CURRENT ROOT SCIENTIFIC CLOSURE ({timestamp}): model_dream_cycle_v1\nAuthority: {CLOSE}\nSHA256: {CLOSE_SHA}\n'
    'Actual:9coldchains/16segments/102000AdamW+backward/43saved zero-update audits. Six policy stops/three caps, normalcomplete/no restart.\n'
    'Current workers/queue=0; training=false. Frozen cap8/thread2 are limits, not current utilization.\n'
    'Remote project: /home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1\n'
    f'All16 review: {FULL}\nAll16 SHA256: {FULL_SHA}\n'
    'Mini common2000 mean95.92350776876076 is .5142214948547613 below matched coldT2. No promotion.\n'
    f'ONE human diagnostic exception: {directive}\nWeak candidate is for diagnosis only; no actual export/upload proof or automatic competition upload.\n'
    'Official scalar informs diagnosis/direction, never epoch/checkpoint choice, online policy reward or label inversion.\n'
    'Source owner finishes diagnostic export; scout prepares ONE next substantial mechanism in parallel. No failed parameter rescue.\n'
    'All source/capsule/gate/oldSAM/T2 control histories remain immutable. Local observer default is read-only; update refuses rootclosure overwrite.\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
supervisor.write_text(header+old,encoding='utf-8');after={str(p):digest(p) for p in preserved}
if before!=after:raise ValueError('Preserved evidence changed')
receipt=HERE/'ROOT_MODEL_DREAM_CLOSED_METADATA_RECEIPT.json'
write_new(receipt,dict(recorded_at_utc=timestamp,root_closure_sha256=CLOSE_SHA,full_review_sha256=FULL_SHA,
    diagnostic_directive=str(directive),diagnostic_directive_sha256=digest(directive),actual_updates=102000,actual_segments=16,saved_audits=43,
    frozen_resource_cap=8,threads_each_worker=2,current_workers=0,remote_project='/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1',
    metadata_hashes={n:digest(TASK/n) for n in ('CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt')},
    preserved_evidence_before=before,preserved_evidence_after=after,no_source_training_score_audit_or_upload_work=True))
print(json.dumps(dict(receipt=str(receipt),sha256=digest(receipt),diagnostic_directive_sha256=digest(directive)),ensure_ascii=False))
