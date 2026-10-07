"""Bind completed six saved points for root fixed-endpoint local metric review."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'cold_sam_v1'
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(TASK));sys.path.insert(0,str(OLD))
from remote import run
import runtime_common as c

def main():
    if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
    if (HERE/'COMPLETED_DELIVERY.json').exists():raise FileExistsError('Preserve completed delivery')
    state=c.read(HERE/'STATE.json')
    if state['status']!='completed_6_saved_audits_pending_root_metrics':raise ValueError('Six-point saved replay is not complete')
    sam=state['receipts']['research_sam/RESULT.json']['receipt']
    rho0=c.read(OLD/'STATE.json')['receipts']['rho0_doublepass/RESULT.json']['receipt']
    for key in ['source_hashes','packet_sha256','config','scope','seed','initial_parameter_sha256','freeze_sha256','capsule_manifest_sha256']:
        if sam[key]!=rho0[key]:raise ValueError('Matched pair differs: '+key)
    if sam['checkpoint_records'][0]['prediction_array_sha256']!=rho0['checkpoint_records'][0]['prediction_array_sha256']:
        raise ValueError('Cold step0 query inference differs across paired initialization')
    complete=state['receipts']['CONTROLLER/RESULT.json']
    expected=dict(pair_total_actual_research_updates=2000,pair_total_actual_backward_calls=4000,pair_total_saved_audits=6)
    if any(complete['receipt'][k]!=v for k,v in expected.items()):raise ValueError('Actual completed count differs')
    binding={method:[dict(r) for r in result['checkpoint_records']] for method,result in [('rho0_doublepass',rho0),('sam_rho005',sam)]}
    if any([r['step'] for r in records]!=[0,500,1000] for records in binding.values()):raise ValueError('Fixed points differ')
    query_hashes={r['query_IDs_sha256'] for records in binding.values() for r in records}
    if len(query_hashes)!=1:raise ValueError('Matched query ID order differs')
    script=f'''import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,'/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1/capsule')
import runtime_common as c
root=Path('/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1')
m,f,d=c.validate_freeze(root/'capsule',root/'RESEARCH_FREEZE.json')
records={binding!r}
for method,points in records.items():
 for r in points:
  for name,key in [('checkpoint','checkpoint_sha256'),('prediction','prediction_sha256'),('FIT_evaluation','FIT_evaluation_sha256')]:
   assert c.sha(r[name])==r[key], 'Saved completed file changed'
controller=root/'sam_recovery_monitored_v1/CONTROLLER/RESULT.json'
assert c.sha(controller)=={complete['sha256']!r}
print(json.dumps(dict(original_capsule_manifest_sha256=c.sha(root/'capsule/CAPSULE.json'),original_freeze_sha256=d,
 immutable_source_hashes=m['source_hashes'],six_checkpoint_prediction_FIT_live_file_hashes_exact=True,
 recovery_controller_result_sha256=c.sha(controller),optimizer_updates=0,query_truth_read=False)))
'''
    final=json.loads(run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script,timeout=30).decode('utf-8'))
    c.write(HERE/'FINAL_LIVE_FILE_BINDING_CHECK.json',final)
    metric_inputs=dict(schema='fixed_f0_SAM_paired_local_metric_inputs_v1',status='six_saved_audits_complete_root_local_scoring_pending',
        scope=sam['scope'],FIT_rows=1468,query_rows=368,query_IDs_sha256=next(iter(query_hashes)),
        packet_sha256=sam['packet_sha256'],initial_parameter_sha256=sam['initial_parameter_sha256'],
        original_freeze_sha256=sam['freeze_sha256'],capsule_manifest_sha256=sam['capsule_manifest_sha256'],
        source_hashes=sam['source_hashes'],config=sam['config'],seed=sam['seed'],
        fixed_readouts=binding,primary_step=1000,secondary_step=500,no_best_epoch_choice=True,
        scored_query_truth_absent_from_training=True,local_truth_reader_is_root_only=True,
        all6_saved_audits_complete=True,pair_actual_updates=2000,pair_actual_backward_calls=4000,
        T2_sameFIT_parent_control_review=str(TASK/'matched_controls_v2/ROOT_COLD_T2_FOUNDATION_REVIEW.json'),
        T2_is_parent_foundation_not_W07_C063=True,own_inner_reused_selection_bias_disclosed=True,
        rule='If delta1000<=0 or delta500<0 stop fixed protocol; positive both is weak direction only, no automatic extension.',
        official_gain_claimed=False,full_Dream_or_new_architecture_claimed=False)
    c.write(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json',metric_inputs)
    c.write(HERE/'COMPLETED_DELIVERY.json',dict(schema='monitored_SAM_actual_complete_delivery_v1',
        status=state['status'],completed_at_utc=datetime.now(timezone.utc).isoformat(),
        root_review_sha256=c.sha(HERE/'ROOT_RECOVERY_SOURCE_REVIEW_v2.json'),
        root_authorization_sha256=c.sha(HERE/'ROOT_RECOVERY_AUTHORIZATION_v2.json'),
        actual_preflight=c.read(HERE/'CUDA_OBSERVER_PREFLIGHT_REMOTE.json'),
        native_launch=c.read(HERE/'RECOVERY_LAUNCH.json'),actual_recovery_result=complete,
        final_live_file_binding_check=final,
        fixed_local_metric_inputs_path=str(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json'),
        fixed_local_metric_inputs_sha256=c.sha(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json'),
        original_failure_cause_unknown=True,original_failure_and_source_freeze_unchanged=True,
        no_guard_bypass_or_tolerance_change=True,rho0_not_rerun=True,no_automatic_retry=True,
        scientific_quality_not_evaluated_here=True,no_query_truth_read=True,current_own_workers=0,current_queued=0))
    old=(TASK/'SUPERVISOR.txt').read_text(encoding='utf-8')
    (HERE/'PRE_RECOVERY_COMPLETE_SUPERVISOR.txt').write_text(old,encoding='utf-8')
    header=f'''CURRENT SAM RECOVERY AUTHORITY ({datetime.now(timezone.utc).isoformat()}):
The fixed f0 pair has actually completed 2000 research AdamW updates / 4000
backward calls. Original rho0 1000 was reused; only previously zero-update SAM
received its missing 1000. All six 0/500/1000 saved complete-state/FIT/query
decoder audits passed exact with zero audit optimizer updates. Controller41884
start ticks1819490 exited normally. No restart or extra research is authorized.
State: {HERE/'STATE.json'}
Check: {HERE/'check_recovery_phase.py'}
Completed delivery: {HERE/'COMPLETED_DELIVERY.json'}
Fixed500/1000 local comparison inputs: {HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json'}
Root must read actual paired metrics and apply the frozen sign gate. No query
truth or quality score was read by this recovery task. Original FIT log failure
cause remains unknown; original fail/source/freeze/packet/config/seed unchanged.
Known cold SAM deepening is not a new architecture or a complete Dream claim.
Historical prior supervision preserved below; current STATE overrides stale
running/failure descriptions. User model-led GPU directive remains applicable.

----- PRESERVED PRIOR SUPERVISION -----
'''
    (TASK/'SUPERVISOR.txt').write_text(header+old,encoding='utf-8')
    current=c.read(TASK/'CURRENT_STATE.json')
    if current['active_phase']!='cold_sam_f0_v1':raise ValueError('Do not overwrite another active phase')
    current.update(SAM_recovery_completed_delivery=str(HERE/'COMPLETED_DELIVERY.json'),
        SAM_recovery_completed_delivery_sha256=c.sha(HERE/'COMPLETED_DELIVERY.json'),
        SAM_fixed_local_metric_inputs=str(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json'),
        SAM_fixed_local_metric_inputs_sha256=c.sha(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json'),
        active_phase_root_scientific_review_pending=True,active_phase_saved_audit_completed_count_at_snapshot=6,
        active_phase_actual_research_AdamW_updates=2000,active_phase_actual_research_backward_calls=4000,
        current_worker_count=0,current_queued_count=0,GPU_research_training_currently_active=False,
        latest_user_model_led_GPU_directive=str(TASK/'USER_MODEL_LED_GPU_DIRECTIVE_20261003_1710.json'))
    c.write(TASK/'CURRENT_STATE.json',current)
    print(json.dumps(dict(completed_delivery=str(HERE/'COMPLETED_DELIVERY.json'),
        completed_delivery_sha256=c.sha(HERE/'COMPLETED_DELIVERY.json'),
        fixed_local_metric_inputs=str(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json'),
        recovery_result_sha256=complete['sha256'],all6_saved_audits_complete=True,actual_research_updates=2000)))

if __name__=='__main__':main()
