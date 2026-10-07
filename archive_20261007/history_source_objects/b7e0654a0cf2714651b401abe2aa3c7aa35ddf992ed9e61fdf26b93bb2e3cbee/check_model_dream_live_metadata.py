"""Local metadata observer only: no SSH, torch, labels, training or decoder calls."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import sys
import uuid
import psutil

HERE = Path(__file__).resolve().parent
TASK = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
STUDY = TASK / 'model_dream_cycle_v1'
RUNTIME = STUDY / 'live_runtime_v3'
FREEZE = STUDY / 'FREEZE_v3.json'
FREEZE_SHA = 'afb1bdcf735cf347b28c02557304f01ce981cd1d87bbf6bf7269024475d3e729'
LAUNCH = STUDY / 'native_controller_launch_v3' / 'LOCAL_NATIVE_LAUNCH_RECEIPT.json'
LAUNCH_SHA = 'dc482f07d38b0d91dc0dab1eec7a0d56fbb9ada42642a6946787177b2d8cdda5'
SAM = HERE.parent / 'cold_sam_recovery_guard_v1'
SAM_CLOSURE = SAM / 'ROOT_FIXED_PAIRED_SAM_REVIEW.json'
SAM_CLOSURE_SHA = 'd1702be7f65ab9651d641fe5a5e1090ca203482ed9a390a0f77229377449db2e'

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')

def local_own_identity(identity):
    try:
        own = psutil.Process(identity['pid'])
        exact = (own.create_time() == identity['created'] and own.exe() == identity['exe']
                 and own.cmdline() == identity['cmdline'])
        return 'alive_exact' if exact else 'identity_mismatch_unknown'
    except psutil.NoSuchProcess:
        return 'confirmed_absent'
    except psutil.Error:
        return 'unknown'

def observe():
    if digest(FREEZE) != FREEZE_SHA or digest(LAUNCH) != LAUNCH_SHA:
        raise ValueError('Actual root-frozen source/launch bytes changed')
    freeze, launch = read(FREEZE), read(LAUNCH)
    for name, expected in (freeze['worker_source_hashes'] | freeze['controller_source_hashes']).items():
        if digest(STUDY / name) != expected:
            raise ValueError('Frozen runtime source changed: ' + name)
    if not launch['actually_launched'] or launch['freeze_sha256'] != FREEZE_SHA:
        raise ValueError('Real authorized native launch required')
    authority_path = RUNTIME / 'CONTROLLER_CURRENT_AUTHORITY.json'
    authority = read(authority_path)
    if authority['source_freeze_sha256'] != FREEZE_SHA \
            or digest(authority['identity_receipt_path']) != authority['identity_receipt_sha256']:
        raise ValueError('Current controller authority binding differs')
    identity = authority['process_identity']
    if identity != launch['local_controller_identity']:
        raise ValueError('New recovery authority requires a separately reviewed metadata binding')
    pointer_path = RUNTIME / 'CURRENT_STATE.json'
    pointer = read(pointer_path)
    state_path = Path(pointer['state_path']).resolve()
    if not state_path.is_relative_to(RUNTIME) or digest(state_path) != pointer['state_sha256'] \
            or pointer['source_freeze_sha256'] != FREEZE_SHA:
        raise ValueError('Actual immutable scheduler state binding differs')
    state = read(state_path)
    if state['simulation_only'] or state['source_freeze_sha256'] != FREEZE_SHA:
        raise ValueError('Only actual live state allowed')
    events = []
    for path in sorted((RUNTIME / 'events').glob('*.json')):
        event = read(path)
        if event['source_freeze_sha256'] != FREEZE_SHA or event['simulation_only']:
            raise ValueError('Actual event source/simulation binding differs')
        events.append((path, event))
    launches = [(path, event) for path, event in events if event['event'] == 'native_worker_launched']
    native = []
    for path, event in launches:
        receipt = event['launch_receipt']
        if not receipt['actually_launched'] or receipt['source_freeze_sha256'] != FREEZE_SHA \
                or digest(event['job_path']) != event['job_sha256']:
            raise ValueError('Actual native launch/job identity differs')
        native.append({'path': str(path), 'sha256': digest(path), 'chain': event['chain'],
                       'target': receipt['target'], 'pid': receipt['process_identity']['pid'],
                       'elapsed_seconds': event['elapsed_seconds']})
    checked, updates, backwards, saved_points = [], 0, 0, 0
    for ref in state['completed_feedback_receipts']:
        path = Path(ref['path'])
        if digest(path) != ref['sha256']:
            raise ValueError('Completed scalar receipt bytes differ')
        aggregate = read(path)
        matched = [(p, e) for p, e in events if e['event'] == 'completed_segment_valid_own_inner_feedback'
                   and e['aggregate_receipt_sha256'] == ref['sha256']]
        if len(matched) != 1:
            raise ValueError('Completed aggregate has no unique post-audit actual event; wait for commit')
        event_path, event = matched[0]
        audit_path = Path(event['saved_state_audit_path'])
        if digest(audit_path) != event['saved_state_audit_sha256']:
            raise ValueError('Existing completed audit receipt differs')
        audit = read(audit_path)
        result_path = audit_path.parent / 'RESULT.json'
        if not audit['passed'] or digest(result_path) != event['worker_result_sha256']:
            raise ValueError('Completed RESULT/existing saved audit not bound')
        result = read(result_path)
        if result['status'] != 'complete' or result['source_freeze_sha256'] != FREEZE_SHA \
                or result['chain'] != aggregate['chain'] \
                or result['AdamW_steps_this_process'] != result['segment_updates'] \
                or result['backward_calls_this_process'] != result['segment_updates']:
            raise ValueError('Checked actual update/backward accounting differs')
        updates += result['segment_updates']
        backwards += result['backward_calls_this_process']
        saved_points += len(audit['checkpoints'])
        checked.append({'chain': aggregate['chain'], 'terminal_step': aggregate['completed_updates'],
                        'actual_segment_updates': result['segment_updates'], 'aggregate_path': str(path),
                        'aggregate_sha256': ref['sha256'], 'actual_completed_feedback_event_path': str(event_path),
                        'actual_completed_feedback_event_sha256': digest(event_path),
                        'actual_completed_feedback_event_elapsed_seconds': event['elapsed_seconds'],
                        'receipt_controller_elapsed_seconds_captured_before_audit': aggregate['controller_elapsed_seconds'],
                        'worker_training_elapsed_seconds_excludes_audit': aggregate['elapsed_seconds'],
                        'saved_audit_path': str(audit_path), 'saved_audit_sha256': digest(audit_path),
                        'audited_saved_points': len(audit['checkpoints'])})
    if updates != sum(chain['completed_updates'] for chain in state['chains']):
        raise ValueError('Audited per-segment versus chain cumulative update accounting differs')
    resource = None
    observations = sorted((RUNTIME / 'resource_observations').glob('*.json'))
    if observations:
        path = observations[-1]
        value = read(path)
        if value['source_freeze_sha256'] != FREEZE_SHA or value['simulation_only']:
            raise ValueError('Resource observation source differs')
        remote = value['remote']
        resource = {'path': str(path), 'sha256': digest(path), 'observed_at_utc': remote['observed_at_utc'],
                    'alive_exact_research_workers': sum(w['identity_status'] == 'alive_exact' for w in remote['workers']),
                    'unknown_worker_identities': sum(w['identity_status'] == 'unknown' for w in remote['workers']),
                    'gpu_aggregate_csv': remote['gpu_aggregate_csv'],
                    'single_snapshot_not_quality_or_optimality': True,
                    'observation_scheduler_slots': value['active_workers'],
                    'observation_checked_updates': value['actual_updates_from_complete_checked_segments'],
                    'not_a_fresh_remote_query': True}
    controller_status = local_own_identity(identity)
    unresolved = any(chain['status'] in ('running', 'queued') for chain in state['chains'])
    failed = (RUNTIME / 'CONTROLLER_FAILED_PRESERVED.json').exists()
    status = ('failed_execution_preserved_no_automatic_retry' if failed else
              'running_native_policy_segments_and_saved_audits' if unresolved and controller_status == 'alive_exact' else
              'all_policy_chains_finished_pending_root_closure' if not unresolved else
              'controller_identity_requires_root_review')
    now = datetime.now(timezone.utc)
    resource_age = None if resource is None else (now - datetime.fromisoformat(resource['observed_at_utc'])).total_seconds()
    current_workers = None if resource is None or resource_age > 180 else resource['alive_exact_research_workers']
    if not unresolved and state['active_workers'] == 0 and controller_status == 'confirmed_absent':
        # Every native segment was consumed only after its own worker exit and
        # saved audit; a closed, absent controller cannot dispatch a new child.
        current_workers = 0
    root_closed = None
    closure_path = STUDY / 'reviews' / 'ROOT_MODEL_DREAM_BATCH_CLOSED.json'
    if closure_path.exists():
        expected = '2c8907b9a1aba8c6570a5fe44b0db268a6fbe5c561a899cd4d19c53ed15c34b1'
        if digest(closure_path) != expected:
            raise ValueError('Known actual root scientific closure bytes differ')
        closure = read(closure_path)
        if closure['source_freeze_sha256'] != FREEZE_SHA or closure['actual_research_AdamW_updates'] != updates or closure['actual_saved_checkpoint_audits'] != saved_points:
            raise ValueError('Root closure differs from actual existing completion receipts')
        status = closure['status']
        root_closed = {'path': str(closure_path), 'sha256': expected, 'status': status}
    return {'schema': 'local_metadata_only_live_pipeline_snapshot_v1', 'observed_at_utc': now.isoformat(),
            'active_phase': 'model_dream_cycle_v1', 'status': status, 'freeze_path': str(FREEZE),
            'freeze_sha256': FREEZE_SHA, 'launch_path': str(LAUNCH), 'launch_sha256': LAUNCH_SHA,
            'controller_authority_path': str(authority_path), 'controller_authority_sha256': digest(authority_path),
            'own_controller_identity': identity, 'own_controller_current_status': controller_status,
            'runtime': str(RUNTIME), 'runtime_current_pointer': str(pointer_path), 'immutable_state': pointer,
            'audited_complete_segments': len(checked), 'audited_actual_updates': updates,
            'audited_actual_backward_calls': backwards, 'audited_saved_points': saved_points,
            'audited_feedback_and_timing': checked, 'native_launch_event_count': len(native),
            'native_launch_events': native, 'initial_cold_native_launch_count': sum(x['target'] == 6000 for x in native),
            'scheduler_held_slots': state['active_workers'], 'reserved_updates': state['reserved_updates'],
            'queued_chains': sum(c['status'] == 'queued' for c in state['chains']),
            'chain_statuses': {c['name']: c['status'] for c in state['chains']},
            'latest_resource_observation': resource, 'resource_observation_age_seconds': resource_age,
            'current_worker_count_if_recent_observation': current_workers,
            'research_pipeline_actual_launched': True,
            'current_GPU_training_from_recent_resource_observation': None if current_workers is None else current_workers > 0,
            'live_policy_adoption_actual': True, 'current_receipt_elapsed_is_not_end_to_end_cost': True,
            'root_scientific_closure': root_closed,
            'post_audit_completed_event_elapsed_is_authority_for_feedback_available_time': True,
            'filename_presence_is_not_audited_completion': True,
            'no_SSH_training_score_or_decoder_called': True, 'no_truth_or_prediction_row_file_opened': True,
            'promotion_or_official_gain_claimed': False}

def update(snapshot, evidence_path):
    if digest(SAM_CLOSURE) != SAM_CLOSURE_SHA:
        raise ValueError('Preserved old SAM closure differs')
    preserved = [SAM / 'STATE.json', SAM.parent / 'cold_sam_v1' / 'STATE.json',
                 SAM.parent / 'cold_sam_v1' / 'FREEZE.json', FREEZE, LAUNCH,
                 STUDY / 'cuda_engineering_receipts_v1' / 'CUDA_GATE_FAILED.json',
                 STUDY / 'cuda_engineering_receipts_v2' / 'CUDA_GATE.json']
    before = {str(path): digest(path) for path in preserved}
    backup = evidence_path.with_suffix('')
    backup.mkdir(exist_ok=False)
    for name in ('CURRENT_STATE.json', 'SETTINGS.json'):
        path = TASK / name
        value = read(path)
        if value['active_phase'] not in ('cold_sam_f0_v1', 'model_dream_cycle_v1'):
            raise ValueError('Another new phase is active; do not overwrite it')
        if value['active_phase'] == 'model_dream_cycle_v1' and value.get('active_phase_root_scientific_review_closed'):
            raise ValueError('Root closure is authoritative; use default observation without metadata update')
        write_new(backup / name, value)
        if value['active_phase'] == 'cold_sam_f0_v1':
            value['historical_closed_SAM_mutable_metadata_backup'] = str(backup / name)
        legacy = value.setdefault('historical_closed_SAM_legacy_aliases', {})
        old_names = ['active_phase_saved_audit_target_count', 'active_phase_engineering_updates',
                     'active_phase_engineering_updates_are_research', 'active_phase_proposal_sha256',
                     'active_phase_fixed_plan', 'active_phase_no_automatic_extension',
                     'active_phase_failure_receipt', 'active_phase_failure_is_model_negative_evidence',
                     'active_phase_actual_research_update_accounting',
                     'active_phase_actual_research_update_accounting_sha256',
                     'active_phase_failure_diagnostic', 'active_phase_failure_cause_not_reproduced',
                     'active_phase_SAM_actual_AdamW_updates', 'active_phase_SAM_actual_backward_calls',
                     'active_phase_SAM_recovery_remote_root', 'active_phase_mechanism_is_known_deepening']
        for key in old_names:
            if key in value and key not in legacy:
                legacy[key] = value.pop(key)
        freeze = read(FREEZE)
        value.update(active_phase='model_dream_cycle_v1', active_phase_status=snapshot['status'],
                     status_authority=str(RUNTIME / 'CURRENT_STATE.json'),
                     status_authority_sha256=snapshot['immutable_state']['state_sha256'],
                     status_authority_sha256_scope='Referenced immutable state, not mutable CURRENT_STATE pointer',
                     live_state_authority=str(RUNTIME / 'CURRENT_STATE.json'),
                     active_phase_runtime=str(RUNTIME), active_phase_immutable_state=snapshot['immutable_state'],
                     active_phase_snapshot_evidence=str(evidence_path),
                     active_phase_launch_receipt=str(LAUNCH), active_phase_launch_receipt_sha256=LAUNCH_SHA,
                     active_phase_own_controller_identity=snapshot['own_controller_identity'],
                     real_own_controller_identity=snapshot['own_controller_identity'],
                     real_own_controller_identity_authority=snapshot['controller_authority_path'],
                     active_phase_controller_local_identity_status=snapshot['own_controller_current_status'],
                     active_phase_check_script=str(Path(__file__).resolve()),
                     active_phase_check_script_sha256=digest(Path(__file__).resolve()),
                     active_phase_check_default_is_local_readonly=True,
                     active_phase_check_update_argument='--update-metadata',
                     real_source_and_recipe_freeze=str(FREEZE), source_freeze_authority=str(FREEZE),
                     active_phase_freeze_sha256=FREEZE_SHA, active_phase_remote_root='/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1',
                     frozen_runtime_state_authority=snapshot['immutable_state']['state_path'],
                     active_phase_fixed_plan={'protocol': freeze['protocol'], 'methods': freeze['methods'],
                                              'fixed_chain_count': 9, 'max_workers': freeze['max_workers'],
                                              'threads_per_worker': freeze['threads_per_worker'],
                                              'maximum_update_budget': freeze['total_update_budget'],
                                              'minimum_initial_nine_chain_updates': freeze['minimum_nine_chain_updates']},
                     active_phase_proposal_sha256=freeze['study_evidence_sha256'],
                     active_phase_proposal_evidence=str(STUDY / 'STUDY_EVIDENCE_v3.json'),
                     active_phase_engineering_updates=15,
                     active_phase_engineering_update_scope='CUDA engineering only: preserved failedv1=6 plus passedv2=9; excludes CPU checks',
                     active_phase_engineering_updates_are_research=False,
                     active_phase_no_automatic_extension_beyond_freeze=True,
                     active_phase_remote_output='/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1/results',
                     active_phase_actual_research_AdamW_updates=snapshot['audited_actual_updates'],
                     active_phase_actual_research_backward_calls=snapshot['audited_actual_backward_calls'],
                     active_phase_completed_research_updates_at_snapshot=snapshot['audited_actual_updates'],
                     active_phase_update_accounting_scope='Only hash-bound audit-complete segments; ongoing and pending-audit updates excluded',
                     active_phase_actual_research_update_accounting=str(evidence_path),
                     active_phase_actual_research_update_accounting_sha256=digest(evidence_path),
                     active_phase_saved_audit_target_count=snapshot['audited_saved_points'] if snapshot['scheduler_held_slots']==0 else None,
                     active_phase_saved_audit_completed_count_at_snapshot=snapshot['audited_saved_points'],
                     active_phase_audited_segments=snapshot['audited_complete_segments'],
                     active_phase_native_launch_events=snapshot['native_launch_event_count'],
                     active_phase_initial_cold_chain_native_launch_count=snapshot['initial_cold_native_launch_count'],
                     active_phase_reserved_updates=snapshot['reserved_updates'],
                     active_phase_scheduler_held_slots=snapshot['scheduler_held_slots'],
                     active_phase_chain_statuses=snapshot['chain_statuses'],
                     active_phase_resource_observation=snapshot['latest_resource_observation'],
                     current_worker_count=snapshot['current_worker_count_if_recent_observation'],
                     active_phase_worker_count_at_snapshot=None if snapshot['latest_resource_observation'] is None else snapshot['latest_resource_observation']['alive_exact_research_workers'],
                     current_worker_count_authority='Latest recorded resource observation; no fresh SSH query; scheduler slots are separate',
                     current_queued_count=snapshot['queued_chains'], active_phase_queued_count_at_snapshot=snapshot['queued_chains'],
                     GPU_research_training_currently_active=snapshot['current_GPU_training_from_recent_resource_observation'],
                     GPU_port_is_implemented_and_training=snapshot['current_GPU_training_from_recent_resource_observation'],
                     next_phase_GPU_research_running_claimed=False,
                     next_phase_status='not_selected_until_current_feedback_and_source_branch',
                     next_pipeline_status='adopted_as_current_actual_phase',
                     next_pipeline_GPU_research_training_active=False,
                     active_phase_live_policy_adoption_actual=True,
                     active_phase_root_scientific_review_pending=True,
                     active_phase_root_scientific_review_closed=False,
                     whole_phase_root_review_closed=False,
                     whole_phase_audit_completed=False,
                     active_phase_saved_filename_is_not_audit_evidence=True,
                     active_phase_end_to_end_cost_authority='Actual completed feedback event.elapsed_seconds, after saved audits; receipt elapsed was captured before audit',
                     historical_closed_SAM_authority=str(SAM_CLOSURE),
                     historical_closed_SAM_sha256=SAM_CLOSURE_SHA,
                     historical_closed_SAM_pair_updates=2000, historical_closed_SAM_saved_audits=6,
                     historical_closed_SAM_stop=True,
                     promotion=False, new_official_gain_or_submission_zip=False,
                     metadata_updated_at_utc=snapshot['observed_at_utc'])
        pending = path.with_name(path.name + '.actual_live_phase_pending')
        write_new(pending, value)
        pending.replace(path)
    supervisor = TASK / 'SUPERVISOR.txt'
    old = supervisor.read_text(encoding='utf-8')
    (backup / 'SUPERVISOR.txt').write_text(old, encoding='utf-8')
    header = (f"CURRENT ACTUAL PHASE ({snapshot['observed_at_utc']}): model_dream_cycle_v1\n"
              f"Status: {snapshot['status']}\nFreeze: {FREEZE}\nFreeze SHA256: {FREEZE_SHA}\n"
              f"Actual controller: PID33800/create1791023543.9193733, status {snapshot['own_controller_current_status']}\n"
              f"Runtime pointer: {RUNTIME / 'CURRENT_STATE.json'}\n"
              f"Current immutable state: {snapshot['immutable_state']['state_path']}\n"
              f"State SHA256: {snapshot['immutable_state']['state_sha256']}\n"
              f"Checked segments={snapshot['audited_complete_segments']}; actual checked updates={snapshot['audited_actual_updates']}; saved audit points={snapshot['audited_saved_points']}.\n"
              f"Native launches={snapshot['native_launch_event_count']}; initial cold chains launched={snapshot['initial_cold_native_launch_count']}; reserved updates={snapshot['reserved_updates']}.\n"
              f"Scheduler-held slots={snapshot['scheduler_held_slots']}; physical worker count is separately timestamped in resource evidence.\n"
              'A RESULT/saved filename is not audit completion. Pending audit and ongoing updates are excluded from checked totals.\n'
              'Receipt controller elapsed was captured before audit; actual completed-feedback event elapsed includes audit before feedback became available.\n'
              f"Local-only short check: {Path(__file__).resolve()}\n"
              'Default observes local receipts and the own controller identity only. --update-metadata refreshes mutable supervision.\n'
              'No SSH, training, decoder audit or quality scoring occurs in this entry point.\n'
              'Old SAM closure d1702be7... remains immutable:2000 updates, six saved audits, stopped without extension.\n'
              'Keep T2 foundation, earlier controls and all frozen source/packet/gate histories; no promotion/official score claim.\n\n'
              '----- PRESERVED PRIOR SUPERVISION -----\n')
    supervisor.write_text(header + old, encoding='utf-8')
    after = {str(path): digest(path) for path in preserved}
    if before != after:
        raise ValueError('Preserved phase/freeze/gate evidence changed')
    write_new(backup / 'MUTABLE_METADATA_UPDATE_RECEIPT.json', {
        'snapshot_evidence': str(evidence_path), 'snapshot_sha256': digest(evidence_path),
        'metadata_hashes': {name: digest(TASK / name) for name in ('CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt')},
        'preserved_evidence_before': before, 'preserved_evidence_after': after,
        'no_source_training_score_or_decoder_mutation': True})

def main():
    if sys.executable.lower() != r'D:\python\python.exe'.lower() or not sys.flags.utf8_mode or not sys.flags.dont_write_bytecode:
        raise ValueError('Dpython -X utf8 -B required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--update-metadata', action='store_true')
    args = parser.parse_args()
    snapshot = observe()
    evidence = HERE / 'observations' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex + '.json')
    write_new(evidence, snapshot)
    if args.update_metadata:
        update(snapshot, evidence)
    print(json.dumps({'evidence': str(evidence), 'sha256': digest(evidence), 'metadata_updated': args.update_metadata,
                      'status': snapshot['status'], 'immutable_state': snapshot['immutable_state'],
                      'checked_updates': snapshot['audited_actual_updates'], 'checked_segments': snapshot['audited_complete_segments'],
                      'native_launch_events': snapshot['native_launch_event_count'],
                      'scheduler_slots': snapshot['scheduler_held_slots'],
                      'recent_physical_workers': snapshot['current_worker_count_if_recent_observation'],
                      'resource_observation_age_seconds': snapshot['resource_observation_age_seconds']}, ensure_ascii=False))

if __name__ == '__main__':
    main()
