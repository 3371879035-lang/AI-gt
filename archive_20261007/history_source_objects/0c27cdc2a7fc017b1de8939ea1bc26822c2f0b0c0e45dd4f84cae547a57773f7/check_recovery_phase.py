"""Read exact own recovery receipts/identity; no prediction arrays or labels."""
from datetime import datetime,timezone
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(TASK));sys.path.insert(0,str(HERE.parent/'cold_sam_v1'))
from remote import run
import runtime_common as c
RROOT='/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1/sam_recovery_monitored_v1'
RPY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'

def main():
    if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
    launch=c.read(HERE/'RECOVERY_LAUNCH.json')
    script=f'''import hashlib,json,os
from pathlib import Path
root=Path({RROOT!r})
names=['CONTROLLER/CONTROLLER_STARTED.json','CONTROLLER/RESULT.json','CONTROLLER/FAILED.json',
 'CONTROLLER/SAM_RESEARCH_VERIFIED.json','research_sam/PID.json','research_sam/CHECKPOINTS.json',
 'research_sam/RESULT.json','research_sam/FAILED.json','research_sam_GUARD_TRACE.json','research_sam_OBSERVER_FAILED.json']
names += [f'CONTROLLER/SAM_step{{step:06d}}_SAVED_DECODER.json' for step in [0,500,1000]]
names += [f'CONTROLLER/SAM_step{{step:06d}}_SAVED_DECODER.json_GUARD_TRACE.json' for step in [0,500,1000]]
receipts={{}}
for name in names:
 p=root/name
 if p.is_file():
  b=p.read_bytes();receipts[name]=dict(receipt=json.loads(b),sha256=hashlib.sha256(b).hexdigest())
live={{}}
if 'CONTROLLER/CONTROLLER_STARTED.json' in receipts:
 ident=receipts['CONTROLLER/CONTROLLER_STARTED.json']['receipt']['own_identity']
 pid=ident['pid'];assert pid=={launch['directly_created_controller_pid']!r}
 p=Path('/proc')/str(pid)/'stat'
 if p.exists():
  stat=p.read_text();tail=stat[stat.rfind(')')+2:].split()
  same=int(tail[19])==ident['start_time_ticks']
  live=dict(pid=pid,start_time_ticks=int(tail[19]),process_state=tail[0],same_created_process=same)
 else:live=dict(pid=pid,currently_exists=False)
print(json.dumps(dict(receipts=receipts,own_controller_live=live)))
'''
    data=json.loads(run(RPY+' -X utf8 -B -',script,timeout=30).decode('utf-8'))
    receipts=data['receipts']
    status='failed_protocol_not_model_negative' if 'CONTROLLER/FAILED.json' in receipts else \
        ('completed_6_saved_audits_pending_root_metrics' if 'CONTROLLER/RESULT.json' in receipts else 'running_monitored_SAM_recovery')
    record=dict(schema='monitored_SAM_recovery_state_snapshot_v1',observed_at_utc=datetime.now(timezone.utc).isoformat(),
        status=status,remote_root=RROOT,receipts=receipts,own_controller_live=data['own_controller_live'],
        source_freeze_unchanged=True,original_cause_unknown=True,no_retry=True,no_rho0_rerun=True,
        query_truth_read=False,quality_score_read=False,original_rho0_actual_updates=1000)
    c.write(HERE/'STATE.json',record)
    current=c.read(TASK/'CURRENT_STATE.json')
    if current['active_phase']!='cold_sam_f0_v1':raise ValueError('Do not overwrite another active scientific phase')
    current.update(active_phase_status=status,status_authority=str(HERE/'STATE.json'),
        active_phase_check_script=str(HERE/'check_recovery_phase.py'),
        real_own_controller_identity_authority=launch['own_identity_authority'],
        active_phase_remote_output=RROOT+'/CONTROLLER',active_phase_SAM_recovery_remote_root=RROOT,
        SAM_recovery_launch_receipt=str(HERE/'RECOVERY_LAUNCH.json'),
        SAM_recovery_root_approval=str(HERE/'ROOT_RECOVERY_AUTHORIZATION_v2.json'),
        SAM_recovery_actual_CUDA_preflight=str(HERE/'CUDA_OBSERVER_PREFLIGHT_REMOTE.json'),
        SAM_recovery_research_started=True,GPU_research_training_currently_active=status=='running_monitored_SAM_recovery',
        next_phase_GPU_research_running_claimed=status=='running_monitored_SAM_recovery',
        GPU_port_is_implemented_and_training=status=='running_monitored_SAM_recovery',
        latest_user_model_led_GPU_directive=str(TASK/'USER_MODEL_LED_GPU_DIRECTIVE_20261003_1710.json'),
        original_zero_update_SAM_failure_preserved=True,original_rho0_not_repeated=True,
        original_FIT_log_failure_cause_unknown=True,metadata_updated_at_utc=record['observed_at_utc'])
    if 'CONTROLLER/CONTROLLER_STARTED.json' in receipts:
        current['real_own_controller_identity']=receipts['CONTROLLER/CONTROLLER_STARTED.json']['receipt']['own_identity']
    complete=receipts.get('CONTROLLER/RESULT.json',{}).get('receipt')
    if complete:
        current.update(active_phase_actual_research_AdamW_updates=complete['pair_total_actual_research_updates'],
            active_phase_actual_research_backward_calls=complete['pair_total_actual_backward_calls'],
            active_phase_SAM_actual_AdamW_updates=1000,active_phase_SAM_actual_backward_calls=2000,
            active_phase_saved_audit_completed_count_at_snapshot=6,current_worker_count=0,current_queued_count=0)
    else:
        current['current_worker_count']=None;current['current_queued_count']=0
    c.write(TASK/'CURRENT_STATE.json',current)
    settings=c.read(TASK/'SETTINGS.json')
    if settings['active_phase']!='cold_sam_f0_v1':raise ValueError('Do not overwrite another active settings phase')
    settings.update(active_phase_status=status,live_state_authority=str(HERE/'STATE.json'),
        active_phase_check_script=str(HERE/'check_recovery_phase.py'),
        active_phase_remote_output=RROOT+'/CONTROLLER',active_phase_launch_receipt=str(HERE/'RECOVERY_LAUNCH.json'),
        latest_user_model_led_GPU_directive=str(TASK/'USER_MODEL_LED_GPU_DIRECTIVE_20261003_1710.json'))
    c.write(TASK/'SETTINGS.json',settings)
    print(json.dumps(dict(status=status,own_controller_live=data['own_controller_live'],
        SAM_saved_audits=sum(n.startswith('CONTROLLER/SAM_step') and n.endswith('_SAVED_DECODER.json') for n in receipts),
        SAM_worker_complete='research_sam/RESULT.json' in receipts,root_state=str(HERE/'STATE.json'))))

if __name__=='__main__':main()
