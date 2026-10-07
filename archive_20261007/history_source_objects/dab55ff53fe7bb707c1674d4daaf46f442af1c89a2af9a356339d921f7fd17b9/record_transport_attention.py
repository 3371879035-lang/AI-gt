"""Mutable attention receipt only; original state/fetch evidence remain unchanged."""
import datetime,hashlib,json,shutil,uuid
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
TASK=BASE.parent.parent/'gpu_breakthrough_20261003'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return {'path':str(p),'sha256':sha(p)}
snapshot=BASE/'controller_v1/runtime_warm_research_v2/snapshots/00000020.json'
assert sha(snapshot)=='ba6342473ae000374cd1cf934a0afffa1c46f43da51b9a3eef13b4205d20d3bb'
s=json.loads(snapshot.read_text('utf8'))['state'];assert s['serial']==20 and 'Invalid download retained' in s['attention']['reason']
now=datetime.datetime.now(datetime.timezone.utc).isoformat();out=BASE/'stage_runtime_v1'/('transport_attention_metadata_'+uuid.uuid4().hex);out.mkdir()
updates={'metadata_updated_at_utc':now,'active_phase_status':'needs_attention_transport_download_failure_not_model_negative',
 'status_authority':str(snapshot),'status_authority_sha256':sha(snapshot),
 'active_phase_immutable_state':dict(ref(snapshot),serial=20),'active_phase_snapshot_serial':20,
 'active_phase_snapshot_path':str(snapshot),'active_phase_snapshot_sha256':sha(snapshot),
 'active_phase_attention':s['attention'],'active_phase_running':False,
 'active_phase_normal_healthy_execution':False,'active_phase_controller_closed':False,'active_phase_native_closed':False,
 'active_phase_failure_is_model_negative':False,'active_phase_automatic_retry':False,'active_phase_completed_audited_scientific_updates':0,
 'active_phase_audited_savepoints':0,'current_worker_count':None,'active_phase_worker_count':None,
 'active_phase_actual_live_worker_count_unknown_at_attention':True,'active_phase_recorded_managed_worker_count':len(s['managed']),
 'current_queued_count':4,'active_phase_queued_count':4,'active_phase_current_worker_count_authority':'Snapshot20 manages8 recorded identities; latest actual alive/dead confirmation is pending Root own-status observation.',
 'GPU_research_training_currently_active':None,'GPU_port_is_implemented_and_training':None,'current_GPU_training_active':None,
 'current_GPU_utilization_percent':None,'current_GPU_memory_used_MiB':None,'current_GPU_power_W':None,
 'active_phase_latest_resource_snapshot_is_historical':True,'active_phase_pipeline_blocked_by_transport':True,
 'active_phase_ongoing_updates_unknown':True,'active_phase_saved_feedback_not_yet_consumed':True,
 'active_phase_transport_failure_detail':'Root reports f0MT RESULT and four checkpoint .pt already downloaded exactly; failure on next FIT decode. Original20 and failed-path evidence preserved; Root alone probes/reviews recovery, no worker retraining.',
 'active_phase_completed_workers_root_reported':8,'active_phase_completed_workers_root_reported_is_local_proof':False,
 'next_pipeline_status':'current_scientific_batch_attention_transport_not_quality_failure',
 'next_pipeline_GPU_training_active':None,'next_pipeline_GPU_research_training_active':None,
 'next_pipeline_current_worker_count':None,'next_pipeline_current_queued_count':4,'next_pipeline_engineering_in_progress':True}
changed=[]
for name in ('CURRENT_STATE.json','SETTINGS.json'):
    p=TASK/name;shutil.copyfile(p,out/(name+'.before'));v=json.loads(p.read_text('utf-8-sig'))
    v.setdefault('mutable_metadata_history',[]).append({'at_utc':now,'previous_sha256':sha(p),'saved_previous_bytes':str(out/(name+'.before')),'previous_snapshot_serial':v.get('active_phase_snapshot_serial')})
    v.update(updates);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');changed.append(ref(p))
p=TASK/'SUPERVISOR.txt';old=p.read_bytes();shutil.copyfile(p,out/'SUPERVISOR.txt.before')
t=(f'CURRENT WARM TRANSPORT ATTENTION ({now})\n'
 'Snapshot20 attention:Runtime validation failed;no model negative reward:Invalid download retained. Original snapshot/state/freeze/sources unchanged. Root owns evidence download/probe and legal source-faithful recovery; no 8chain retraining or automatic retry.\n'
 f'Attention snapshot:{snapshot}\nSHA256:{sha(snapshot)}\n'
 '8recordedmanagedworker identities/4pending;latestactualalive/deadstatusandcurrentGPU utilizationunknownhere. Earlier exact8running/99% was snapshot19 and is historical. Root reports8worker terminal states completed, receipts/audits not consumed yet;scientificallyauditedupdates0. Do not callhealthyactive,nor interpret transportfailure as negative modelscore.\n'
 f'Read-only helper:{BASE / "stage_runtime_v1/check_warm_phase.py"}\nNo source/config/freeze/restart/metrics action by this metadata update.\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
p.write_bytes(t.encode()+old);changed.append(ref(p))
receipt={'schema':'warm_transport_attention_mutable_metadata_v1','at_utc':now,'attention_snapshot':ref(snapshot),'changed':changed,
 'remote_probes_training_or_retry_calls':0,'model_negative_claimed':False,'original_freeze_state_fetch_records_modified':False}
p=out/'RECEIPT.json';p.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(ref(p),ensure_ascii=False))
