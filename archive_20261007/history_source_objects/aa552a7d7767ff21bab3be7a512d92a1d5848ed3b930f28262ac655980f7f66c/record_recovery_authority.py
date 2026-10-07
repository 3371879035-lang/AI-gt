"""Update mutable supervision from a read-only recovery snapshot; never tick runtime."""
import datetime,hashlib,importlib.util,json,shutil,uuid
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
TASK=BASE.parent.parent/'gpu_breakthrough_20261003'
HERE=BASE/'stage_runtime_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
spec=importlib.util.spec_from_file_location('own_warm_readonly',HERE/'check_warm_phase.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
r=m.observe(m.CONFIG,'b4687c02f2fa3bba873abe5c4dd84707cfe0e52edaa497a1b1c57d845847e2cf',False)
assert r['recovery_authority'] and r['controller_identity']['pid']==35984
assert r['controller_identity_status']==dict(alive=True,identity_status='own_identity_exact')
snapshot=r['immutable_snapshot'];state=read(snapshot['path'])['state'];authority=m.read(m.RECOVERY,m.RECOVERY_SHA)
old=read(authority['last_valid_snapshot']['path'])['state']
old_ids={v['chain_id']:v['identity'] for v in old['managed'].values()}
workers=[v for v in state['managed'].values() if v['kind']=='worker']
only_completed_old_workers=all(v['chain_id'] in old_ids and v['identity']==old_ids[v['chain_id']] for v in workers)
worker_count=0 if only_completed_old_workers else None
queued=sum(v=='pending' for v in r['chain_statuses'].values())
now=datetime.datetime.now(datetime.timezone.utc).isoformat();out=HERE/('recovery_authority_metadata_'+uuid.uuid4().hex);out.mkdir()
observation=out/'LOCAL_OBSERVATION.json';observation.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
config=read(m.CONFIG);contract=read(config['contract']['path']);freeze=contract['study_binding']['freeze_sha256']
launch=BASE/'root_warm_admission_v1/scientific_live_admission_v2/RECOVERY_LAUNCH_v2.json'
assert read(launch)['new_ledger_directory']==r['runtime'] and read(launch)['recovery_authority_sha256']==m.RECOVERY_SHA
updates={
 'metadata_updated_at_utc':now,'active_phase':'followup_model_proposal_v1','active_phase_name':'warm_adaptation_research_v1',
 'active_phase_status':'collecting_saved_audits' if r['attention'] is None else 'needs_attention_recovery_protocol_not_model_negative',
 'status_authority':snapshot['path'],'status_authority_sha256':snapshot['sha256'],
 'status_authority_sha256_scope':'Actual immutable recovery ledger snapshot; original attention20 retained, same source/config/scientific budget.',
 'active_phase_runtime':r['runtime'],'active_phase_native_run_directory':r['runtime'],
 'active_phase_immutable_state':dict(snapshot,serial=r['serial']),'active_phase_snapshot_serial':r['serial'],
 'active_phase_snapshot_path':snapshot['path'],'active_phase_snapshot_sha256':snapshot['sha256'],
 'active_phase_snapshot_evidence':str(observation),'active_phase_snapshot_evidence_sha256':sha(observation),
 'active_phase_controller_own_identity':r['controller_identity'],'active_phase_own_controller_identity':r['controller_identity'],
 'active_phase_controller_local_identity_status':'own_identity_exact_alive','active_phase_own_controller_identity_authority':str(observation),
 'active_phase_launch_receipt':str(launch),'active_phase_launch_receipt_sha256':sha(launch),
 'active_phase_recovery_authority':r['recovery_authority'],'active_phase_preserved_transport_fault':authority['fault_snapshot'],
 'active_phase_first_download_failure_cause':authority['first_download_failure_cause'],
 'active_phase_attention':r['attention'],'active_phase_controller_closed':r['closed'],'active_phase_native_closed':r['closed'],
 'active_phase_running':not r['closed'] and r['attention'] is None,'active_phase_normal_healthy_execution':r['attention'] is None,
 'active_phase_failure_is_model_negative':False,'active_phase_pipeline_blocked_by_transport':r['attention'] is not None,
 'active_phase_automatic_retry':False,'active_phase_completed':False,
 'current_worker_count':worker_count,'active_phase_worker_count':worker_count,'active_phase_worker_count_at_snapshot':worker_count,
 'current_queued_count':queued,'active_phase_queued_count':queued,'active_phase_queued_count_at_snapshot':queued,
 'active_phase_current_worker_count_authority':authority['transfer_diagnosis'],'current_worker_count_authority':authority['transfer_diagnosis']['path'],
 'active_phase_recorded_managed_worker_count':len(workers),'active_phase_managed_children_at_snapshot':len(state['managed']),
 'active_phase_audit_process_count':r['managed_audit_count'],'active_phase_actual_audit_process_count_at_snapshot':r['managed_audit_count'],
 'active_phase_actual_live_worker_count_unknown_at_attention':not only_completed_old_workers,
 'active_phase_all_live_workers_identity_exact':None,'active_phase_completed_workers_root_reported':8,
 'active_phase_completed_workers_root_reported_is_local_proof':True,'active_phase_worker_completion_proof':authority['transfer_diagnosis'],
 'active_phase_worker_completed_updates_before_saved_audit':48000,
 'active_phase_worker_result_validated_updates':r['worker_result_validated_scientific_updates'],
 'active_phase_completed_audited_scientific_updates':r['audited_scientific_updates'],
 'active_phase_actual_research_AdamW_updates':r['audited_scientific_updates'],
 'active_phase_actual_research_backward_calls':r['audited_scientific_updates'],
 'active_phase_audited_backward_calls':r['audited_scientific_updates'],
 'active_phase_completed_research_updates':r['audited_scientific_updates'],
 'active_phase_completed_research_updates_at_snapshot':r['audited_scientific_updates'],
 'active_phase_actual_completed_updates':r['audited_scientific_updates'],
 'active_phase_actual_optimizer_updates':r['audited_scientific_updates'],'active_phase_actual_backward_calls':r['audited_scientific_updates'],
 'active_phase_completed_research_updates_alias_scope':'New supervised stage saved-audited updates only; 48000 completed worker-reported steps are a separate preaudit account.',
 'active_phase_actual_updates_alias_scope':'New supervised stage saved-audited updates only; prior SSL/head ancestry excluded.',
 'active_phase_audited_savepoints':r['completed_audited_savepoints'],'active_phase_completed_saved_checkpoint_points':r['completed_audited_savepoints'],
 'active_phase_saved_audit_completed_count_at_snapshot':r['completed_audited_savepoints'],
 'active_phase_audited_segments':sum(v=='audited' for v in r['chain_statuses'].values()),
 'active_phase_ongoing_updates_unknown':not only_completed_old_workers,'active_phase_saved_feedback_not_yet_consumed':True,
 'active_phase_root_review_closed':False,'active_phase_root_review_pending':True,
 'active_phase_root_scientific_review_closed':False,'active_phase_root_scientific_review_pending':True,'root_closure_sha256':None,
 'active_phase_freeze_sha256':freeze,'active_phase_source_bundle_sha256':contract['study_binding']['source_bundle_sha256'],
 'active_phase_proposal_evidence':str(BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json'),
 'active_phase_proposal_sha256':contract['study_binding']['proposal_sha256'],
 'active_phase_contract':config['contract']['path'],'active_phase_contract_sha256':config['contract']['sha256'],
 'active_phase_config':str(m.CONFIG),'active_phase_config_sha256':r['config']['sha256'],
 'active_phase_remote_root':config['transport']['remote_root'],'active_phase_remote_output':config['transport']['remote_root']+'/outputs',
 'active_phase_budget_updates':72000,'active_phase_initial_admitted_updates':72000,'active_phase_initial_admitted_scientific_updates':72000,
 'active_phase_current_optimizer_updates':0 if only_completed_old_workers else None,
 'GPU_port_is_implemented_and_training':False if only_completed_old_workers else None,
 'GPU_research_training_currently_active':False if only_completed_old_workers else None,
 'current_GPU_training_active':False if only_completed_old_workers else None,
 'active_phase_latest_resource_snapshot_is_historical':True,
 'active_phase_shortcheck_entry':str(HERE/'check_warm_phase.py'),'active_phase_shortcheck_entry_sha256':sha(HERE/'check_warm_phase.py'),
 'active_phase_check_script':str(HERE/'check_warm_phase.py'),'active_phase_check_script_sha256':sha(HERE/'check_warm_phase.py'),
 'next_pipeline_status':'actual_scientific_saved_audits_collecting_recovery_fork',
 'next_pipeline_engineering_in_progress':False,'next_pipeline_GPU_training_active':False if only_completed_old_workers else None,
 'next_pipeline_GPU_research_training_active':False if only_completed_old_workers else None,
 'next_pipeline_current_worker_count':worker_count,'next_pipeline_current_queued_count':queued,
 'next_pipeline_actual_research_updates':r['audited_scientific_updates'],
 'next_pipeline_scientific_updates_completed':r['audited_scientific_updates'],
 'next_pipeline_actual_research_updates_alias_scope':'Current newstage saved-audited updates; separate48000 preaudit worker reports.',
 'next_pipeline_native_source_status':'Actual native scientific entry and source-faithful download-recovery entry launched; immutable source unchanged.',
 'next_pipeline_CUDA_engineering_alias_scope':'Core42 engineering updates plus one representative whole-worker zero-entry/freshquery replay passed; separate from scientific results.',
 'active_phase_completed_training_relaunches':0,'active_phase_OFFICIAL_reward':False,
}
obsolete=['active_phase_audited_SSL_updates','active_phase_audited_head_updates','active_phase_checked_SSL_boundaries',
 'active_phase_checked_common_heads','active_phase_model_continuation_decisions','active_phase_root_full_curve_closure',
 'active_phase_root_full_curve_closure_sha256','active_phase_all60_independent_review','active_phase_all60_independent_review_sha256',
 'active_phase_root_primary_review','active_phase_root_primary_review_sha256','active_phase_root_actual_live_review',
 'active_phase_root_actual_live_review_sha256','active_phase_staging_receipt','active_phase_engineering_CUDA_updates',
 'active_phase_engineering_production_CPU_updates','active_phase_engineering_primitive_CPU_updates']
changed=[]
for name in ('CURRENT_STATE.json','SETTINGS.json'):
 p=TASK/name;shutil.copyfile(p,out/(name+'.before'));v=read(p)
 v.setdefault('mutable_metadata_history',[]).append(dict(at_utc=now,previous_sha256=sha(p),saved_previous_bytes=str(out/(name+'.before')),previous_snapshot_serial=v.get('active_phase_snapshot_serial')))
 v['prior_main_aliases_before_recovery_snapshot_'+str(r['serial'])]={k:v[k] for k in list(updates)+obsolete if k in v}
 for k in obsolete:v.pop(k,None)
 v.update(updates);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');changed.append(ref(p))
p=TASK/'SUPERVISOR.txt';oldbytes=p.read_bytes();shutil.copyfile(p,out/'SUPERVISOR.txt.before')
text=(f'CURRENT WARM SAVED-AUDIT RECOVERY ({now})\n'
 f'Active physical ledger:{r["runtime"]}\nLatest immutable snapshot:{snapshot["path"]}\nSHA256:{snapshot["sha256"]}\n'
 f'Local own controller35984 exactalive;attention={r["attention"]};closed={r["closed"]}. Current trainingworkers={worker_count};pendingfirstlaunch={queued};managedaudit={r["managed_audit_count"]}.\n'
 f'Original8worker RESULT6000/completed identitiesabsent:48000 preaudit steps, noFAILED. Native acceptedresults:{r["worker_result_validated_scientific_updates"]}updates;independent saved-audited:{r["audited_scientific_updates"]}updates/{r["completed_audited_savepoints"]}points. Managed original workerrecords are completed receipt collection, notrunningtraining.\n'
 'Original fault20 and source/config/freeze retained;firstdownloadfailurecauseUNKNOWN. Explicit Rootauthority9c49 recovery only;no completedtrainingrelaunch. Fourf2 firstlaunches remain authorized under original72000total budget. Noofficialreward or qualityclaim. EarlierGPU99% resource snapshot is historical.\n'
 f'Read-only helper:{HERE / "check_warm_phase.py"}\nDefault selects exactadmitted recovery fork whenLATESTexists;--remote onlyownrecordedidentities+GPU/CPU/RAMaggregate. No nativeconstruct/tick/truth/score/audit/launch.\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
p.write_bytes(text.encode('utf8')+oldbytes);changed.append(ref(p))
receipt=dict(schema='warm_recovery_authority_mutable_metadata_v1',at_utc=now,observation=ref(observation),recovery_authority=r['recovery_authority'],changed=changed,
 source_freeze_config_fault_modified=False,training_audit_launch_or_remote_probe_calls=0,completed_training_relaunches=0,physical_runtime=r['runtime'],serial=r['serial'])
p=out/'RECEIPT.json';p.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(ref(p),ensure_ascii=False))
