"""Clarify mutable completed-pair alias; original FAILED accounting unchanged."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(HERE.parent/'cold_sam_v1'))
import runtime_common as c
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
current=c.read(TASK/'CURRENT_STATE.json')
if current['active_phase']!='cold_sam_f0_v1':raise ValueError('Do not modify another phase')
current.update(active_phase_completed_research_updates_at_snapshot=2000,
 active_phase_completed_research_updates_alias_scope='Completed matched pair: reused original rho01000 + monitored SAM1000',
 original_failed_pair_verified_control_updates=1000,
 original_failed_pair_update_accounting_preserved=str(HERE.parent/'cold_sam_v1/FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json'),
 active_phase_actual_research_update_accounting=str(HERE/'COMPLETED_DELIVERY.json'),
 active_phase_actual_research_update_accounting_sha256=c.sha(HERE/'COMPLETED_DELIVERY.json'),
 pair_actual_research_AdamW_updates=2000,SAM_completed_actual_AdamW_updates=1000,
 rho0_reused_completed_actual_AdamW_updates=1000,rho0_additional_AdamW_updates=0,
 current_worker_count=0,current_queued_count=0,GPU_research_training_currently_active=False,
 GPU_port_is_implemented_and_training=False,next_phase_GPU_research_running_claimed=False)
c.write(TASK/'CURRENT_STATE.json',current)
print('Completed-pair alias=2000, SAM1000, rho0reused1000/new0, currentworker0/GPUtrainingfalse; original FAILED unchanged.')
