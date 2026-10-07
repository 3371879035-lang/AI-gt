"""Aggregate truthful one-time failed-pair delivery; immutable receipts preserved."""
from datetime import datetime,timezone
from pathlib import Path
import sys
import runtime_common as c
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
account=c.read(HERE/'FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json')
state=c.read(HERE/'STATE.json')
current=c.read(TASK/'CURRENT_STATE.json')
if current['active_phase']!='cold_sam_f0_v1' or current['active_phase_status']!='failed_protocol_not_model_negative':
    raise ValueError('Only the accurate failed task metadata may be extended')
current.update(active_phase_actual_research_update_accounting=str(HERE/'FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json'),
 active_phase_actual_research_AdamW_updates=1000,active_phase_actual_research_backward_calls=2000,
 active_phase_SAM_actual_AdamW_updates=0,active_phase_SAM_actual_backward_calls=0,
 active_phase_actual_research_update_accounting_sha256=c.sha(HERE/'FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json'),
 active_phase_failure_diagnostic=str(HERE/'FIT_PACKET_GUARD_DIAGNOSTIC_REMOTE_v1.json'),
 active_phase_failure_cause_not_reproduced=True,current_worker_count=0,current_queued_count=0,
 current_worker_count_authority='Controller waited own SAM child exit1, recorded FAILED, own controller exited; no restart')
c.write(TASK/'CURRENT_STATE.json',current)
receipt=dict(schema='cold_sam_actual_runtime_delivery_v1',created_at_utc=datetime.now(timezone.utc).isoformat(),
 status='failed_protocol_not_model_negative',formal_launch_count=1,automatic_retries=0,
 proposal_path=str(HERE.parent/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'),
 proposal_sha256=c.sha(HERE.parent/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'),
 CPU_gate_path=str(HERE/'ENGINEERING_GATE_CPU_v2.json'),CPU_gate_sha256=c.sha(HERE/'ENGINEERING_GATE_CPU_v2.json'),
 remote_root='/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1',
 remote_capsule='/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1/capsule',
 remote_output='/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1/research_run_v1',
 capsule_manifest_sha256=c.read(HERE/'STAGING.json')['capsule_manifest_sha256'],
 CUDA_gate=c.read(HERE/'CUDA_GATE_COMPLETE.json'),
 local_paths={n:str(HERE/n) for n in ['STAGING.json','FREEZE.json','LAUNCH.json','STATE.json',
  'FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json','SAM_CHILD_START_FAILURE_LOG.json',
  'FIT_PACKET_GUARD_DIAGNOSTIC_REMOTE_v1.json','check_cold_sam_phase.py']},
 local_hashes={n:c.sha(HERE/n) for n in ['STAGING.json','FREEZE.json','LAUNCH.json',
  'FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json','SAM_CHILD_START_FAILURE_LOG.json',
  'FIT_PACKET_GUARD_DIAGNOSTIC_REMOTE_v1.json','check_cold_sam_phase.py']},
 actual_research_accounting=account,all6saved_audits_complete=False,three_rho0_saved_audits_complete=True,
 query_truth_transferred=False,research_query_metrics_read=False,
 observed_fail_stage='FIT packet guard before SAM model construction',failure_not_reproduced_by_zero_update_diagnostic=True,
 no_model_negative_result=True,no_gain_or_official_claim=True,proposal_and_capsule_immutable=True,
 original_controller_unknown_failure_receipt_preserved=True,
 next_required='Independent guard diagnosis and explicit recovery/source-gate protocol; do not rerun completed rho0',
 metadata_paths={n:str(TASK/n) for n in ['CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt']})
c.write(HERE/'RUNTIME_DELIVERY.json',receipt)
print('FAILED protocol receipt preserved; actual research1000, SAM0, saved audits3/6, no retries.')
