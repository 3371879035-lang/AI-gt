"""Point only the task's mutable metadata at the real unique launched phase."""
from datetime import datetime, timezone
from pathlib import Path
import sys
import runtime_common as c
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')

def main():
    if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
    launch=c.read(HERE/'LAUNCH.json');state=c.read(HERE/'STATE.json')
    started=state['receipts']['CONTROLLER_STARTED.json']['receipt']
    ident=started['own_process']
    if ident['pid']!=launch['native_created_controller_pid']:raise ValueError('Real own controller identity differs')
    if state['own_controller_live'].get('same_created_process') is not True and state['status']=='running':
        raise ValueError('Running process identity was not observed')
    current=c.read(TASK/'CURRENT_STATE.json');settings=c.read(TASK/'SETTINGS.json')
    if current['active_phase']!='conditional_energy_v2':raise ValueError('Metadata was already advanced; no overwrite/retry')
    if current['latest_root_completed_curve_review_sha256']!=c.ROOT_CLOSED_SHA:
        raise ValueError('Preserved completed root closure differs')
    c.write(HERE/'PRE_PHASE_CURRENT_STATE.json',current)
    c.write(HERE/'PRE_PHASE_SETTINGS.json',settings)
    old_super=(TASK/'SUPERVISOR.txt').read_text(encoding='utf-8-sig')
    (HERE/'PRE_PHASE_SUPERVISOR.txt').write_text(old_super,encoding='utf-8')
    prior={key:current[key] for key in ['active_phase','active_phase_status','status_authority',
        'real_own_controller_identity','real_source_and_recipe_freeze','real_gpu_snapshot']}
    failure=state['receipts'].get('FAILED.json',{}).get('receipt',{})
    prior_completed=failure.get('completed_verified_children',[])
    audit_count=sum(len(r.get('saved_decoder_audits',[])) for r in prior_completed)
    protocol_status='failed_protocol_not_model_negative' if state['status']=='failed' else state['status']
    current.update(active_phase='cold_sam_f0_v1',active_phase_status=protocol_status,
        status_authority=str(HERE/'STATE.json'),real_own_controller_identity=ident,
        real_own_controller_identity_authority=launch['controller_identity_authority'],
        real_source_and_recipe_freeze=str(HERE/'FREEZE.json'),
        real_source_and_recipe_freeze_sha256=c.sha(HERE/'FREEZE.json'),
        real_gpu_snapshot=None,old_phase_closed_authority=prior,
        active_phase_remote_root=launch['output'].rsplit('/',1)[0],active_phase_remote_output=launch['output'],
        active_phase_check_script=str(HERE/'check_cold_sam_phase.py'),
        active_phase_launch_receipt=str(HERE/'LAUNCH.json'),
        next_phase_status=protocol_status,next_phase_GPU_research_running_claimed=state['status']=='running',
        GPU_research_training_currently_active=state['status']=='running',
        GPU_port_is_implemented_and_training=state['status']=='running',
        active_phase_worker_count_at_snapshot=None,active_phase_queued_count_at_snapshot=None,
        current_worker_count=None,current_queued_count=None,
        current_worker_count_authority='Own PID and saved checkpoint/RESULT receipts; no aggregate count invented',
        active_phase_saved_audit_target_count=6,active_phase_saved_audit_completed_count_at_snapshot=audit_count,
        active_phase_completed_research_updates_at_snapshot=failure.get('verified_completed_updates'),
        active_phase_engineering_updates=10,active_phase_engineering_updates_are_research=False,
        active_phase_proposal_sha256='8b7cdcfce80f42392f55e7842ee3d0aa12471c328a5fdbaaa46a9eb7c46d3dd5',
        active_phase_fixed_plan=started['plan'],active_phase_no_automatic_extension=True,
        latest_user_research_autonomy_correction=str(TASK/'USER_RESEARCH_AUTONOMY_CORRECTION.json'),
        active_phase_failure_receipt=str(HERE/'STATE.json')+'#receipts/FAILED.json',
        active_phase_failure_is_model_negative_evidence=False,
        metadata_updated_at_utc=datetime.now(timezone.utc).isoformat())
    settings.update(active_phase='cold_sam_f0_v1',active_phase_status=protocol_status,remote_project=launch['output'].rsplit('/',1)[0],
        max_gpu_workers=1,cpu_threads_each_gpu_worker=2,
        source_freeze_authority=str(HERE/'FREEZE.json'),live_state_authority=str(HERE/'STATE.json'),
        active_phase_launch_receipt=str(HERE/'LAUNCH.json'),active_phase_check_script=str(HERE/'check_cold_sam_phase.py'),
        active_phase_remote_output=launch['output'],active_phase_own_controller_identity=ident,
        active_phase_saved_audit_integrated=True,active_phase_saved_audit_target_count=6,
        completed_segment_review=None,post_batch_audit_launcher=None,
        old_completed_phase_audit_authority='conditional_energy_v2/reviews/ROOT_CONDITIONAL_ENERGY_BATCH_CLOSED.json',
        fixed_total_research_updates=2000,primary_endpoint_step=1000,secondary_endpoint_step=500,
        full_Dream_RSI_claimed=False,active_phase_mechanism_is_known_deepening=True,
        latest_user_research_autonomy_correction=str(TASK/'USER_RESEARCH_AUTONOMY_CORRECTION.json'),
        active_phase_no_automatic_extension=True)
    c.write(TASK/'CURRENT_STATE.json',current);c.write(TASK/'SETTINGS.json',settings)
    header=f'''CURRENT ACTIVE AUTHORITY (updated {current['metadata_updated_at_utc']}): cold_sam_f0_v1.
This overrides the historical phase descriptors preserved below.
Observed protocol status: {protocol_status}. Do not restart completed or failed workers.
The unique native controller PID is {ident['pid']}, start_time_ticks {ident['start_time_ticks']}.
Local STATE: {HERE/'STATE.json'}
Local immutable FREEZE: {HERE/'FREEZE.json'}
Local unique LAUNCH: {HERE/'LAUNCH.json'}
Read-only phase check: {HERE/'check_cold_sam_phase.py'}
Remote phase output: {launch['output']}
Remote actual controller identity: {launch['controller_identity_authority']}
Actual source/FIT-only CUDA engineering gate passed before this unique launch;
engineering 10 optimizer updates are separate from research updates. The frozen
f0 two-arm protocol runs rho0_doublepass and sam_rho005, each fresh 1000 updates,
fixed 0/500/1000 saved points, then six fresh complete-state/FIT/query decoder
audits with zero optimizer updates. Query truth is absent from the capsule.
Review the complete RESULT and all six audits before root local metric/sign gate.
No best-epoch choice, retry, method/radius/seed sweep or extra budget is authorized.
The independent proposing model selected this known mechanism deepening. The
predictor does not design new structures; do not claim new architecture or full
Dream-RSI. Prior conditional_energy_v2 is closed/audited and must not restart.
Preserve the historical supervisor text below as prior-phase evidence.

----- PRESERVED PRIOR SUPERVISION -----
'''
    (TASK/'SUPERVISOR.txt').write_text(header+old_super,encoding='utf-8')
    c.write(HERE/'TASK_METADATA_UPDATED.json',dict(updated_at_utc=current['metadata_updated_at_utc'],
        active_phase='cold_sam_f0_v1',controller_identity=ident,source_freeze_sha256=c.sha(HERE/'FREEZE.json'),
        paths={name:str(TASK/name) for name in ['CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt']},
        hashes={name:c.sha(TASK/name) for name in ['CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt']},
        closed_phase_records_modified=False,proposal_modified=False))
    print('Task metadata now points to the real unique cold_sam_f0_v1 controller.')

if __name__=='__main__':main()
