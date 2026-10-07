"""Read only this phase's receipts/own identities; optional mutable metadata refresh.

No training, decoder audit, scoring, launch, restart or source mutation occurs.
--remote asks the admitted adapter for aggregate resources/recorded own PIDs.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,sys,argparse,subprocess,uuid
import psutil
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
FROZEN=HERE/'scientific_freeze_v1'
CONFIG=FROZEN/'RUNTIME_CONFIG.json';CONFIG_SHA='a95c3d691a63d6270d26bbe9cacfc923b2cc7780f09e9fdb8bb459a99ffda2f5'
ROOTLIVE=FROZEN/'ROOT_ACTUAL_LIVE_1791030831033099200.json'
ROOTLIVE_SHA='6baeb73df07ce9cce4981726afee3d83d6cb17c1d433c7ed8346c02cffe86f15'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p,expected=None):
 p=Path(p);assert p.is_file() and not p.is_symlink()
 if expected is not None:assert sha(p)==expected
 return json.loads(p.read_text(encoding='utf-8-sig'))
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,v):
 assert not p.exists()
 p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def own_status(identity):
 try:
  p=psutil.Process(identity['pid'])
  if p.create_time()!=identity['create_time']:return 'PID_reused_no_other_fields_read'
  if p.exe()!=identity['exe']:return 'own_executable_mismatch'
  if p.cmdline()!=identity['cmdline']:return 'own_argv_mismatch'
  return 'own_identity_exact_alive' if p.is_running() and p.status()!=psutil.STATUS_ZOMBIE else 'own_identity_exact_ended'
 except psutil.NoSuchProcess:return 'confirmed_absent'
 except psutil.Error:return 'unknown_no_restart'

def observe(remote=False):
 config=read(CONFIG,CONFIG_SHA);rootlive=read(ROOTLIVE,ROOTLIVE_SHA)
 assert rootlive['research_started_not_claimed_completed'] is True
 for n,h in dict(config['source_hashes'],**config['native_source_hashes']).items():assert sha(BASE/'controller_v1'/n)==h
 contract=read(config['contract']['path'],config['contract']['sha256'])
 assert contract['study_binding']['freeze_sha256']==sha(FROZEN/'FREEZE.json')
 runtime=Path(config['run_directory']);pointer=runtime/'LATEST.json';latest=read(pointer)
 snapshot=read(latest['path'],latest['sha256']);state=snapshot['state']
 assert digest(state)==snapshot['state_sha256'] and state['config_sha256']==CONFIG_SHA
 nested=state['controller'];assert digest(nested['state'])==nested['state_sha256'];c=nested['state']
 assert c['study_binding']==contract['study_binding'] and state['native_source_hashes']==config['native_source_hashes']
 driver_path=runtime/'DRIVER_23972.json';driver=read(driver_path)
 assert driver['process_identity']==rootlive['driver_identity'] and driver['config_sha256']==CONFIG_SHA
 remote_result=None
 if remote:
  argv=[sys.executable,'-X','utf8','-B',str(BASE/'controller_v1/runtime_adapter.py'),
   '--config',str(CONFIG),'--config-sha',CONFIG_SHA,'--resume-snapshot',latest['path'],
   '--resume-snapshot-sha',latest['sha256'],'--read-only']
  r=subprocess.run(argv,capture_output=True,text=True,encoding='utf-8',timeout=60)
  assert r.returncode==0,r.stderr[-4000:]
  remote_result=json.loads(r.stdout)
 statuses=remote_result['statuses'] if remote_result else None
 physical_workers=sum(k.startswith('worker:') and v.get('alive') is True and v.get('identity_status')=='own_identity_exact'
  for k,v in statuses.items()) if statuses is not None else None
 physical_audits=sum(k.startswith('audit:') and v.get('alive') is True and v.get('identity_status')=='own_identity_exact'
  for k,v in statuses.items()) if statuses is not None else None
 unknown=sum(v.get('alive') is None for v in statuses.values()) if statuses is not None else None
 chains=c['chains'];ssl=sum(v['SSL_updates'] for v in chains.values());head=sum(v['head_updates'] for v in chains.values())
 backs=sum(v['SSL_backward_calls']+v['head_backward_calls'] for v in chains.values());assert ssl+head==backs
 inflight_names={v['intent']['chain_id'] for v in c['inflight'].values()}
 pending=sum(v['head_steps']<c['common_head_target'] and k not in inflight_names for k,v in chains.items())
 auditpoints=0;segments=0
 for v in chains.values():
  for execution in v['stage_receipts'].values():
   audit=read(execution['saved_audit_path'],execution['saved_audit_sha256'])
   assert audit['passed'] and audit['optimizer_updates']==0
   auditpoints+=audit['checked_saved_point_count'];segments+=1
 stderr=FROZEN/'root_native_launch_2046e9d6e74648e186a637d4ef8d9e09/stderr.log'
 local_status=own_status(driver['process_identity'])
 summary=dict(schema='feature_phase_readonly_observation_v1',at_utc=datetime.now(timezone.utc).isoformat(),
  config=ref(CONFIG),root_actual_live=ref(ROOTLIVE),source_freeze=ref(FROZEN/'FREEZE.json'),
  runtime=str(runtime),LATEST_pointer=str(pointer),snapshot=latest,snapshot_state_sha256=snapshot['state_sha256'],
  runtime_serial=state['serial'],phase=c['phase'],common_head_target=c['common_head_target'],attention=state['attention'],closed=state['closed'],
  local_driver=ref(driver_path),local_driver_identity=driver['process_identity'],local_driver_status=local_status,
  managed_children_at_snapshot=len(state['managed']),outstanding_intents_at_snapshot=len(c['inflight']),
  pending_not_inflight_chain_count=pending,pending_count_is_not_native_training=True,
  audited_SSL_updates=ssl,audited_head_updates=head,audited_optimizer_updates=ssl+head,audited_backward_calls=backs,
  audited_segments=segments,audited_saved_points=auditpoints,ongoing_or_pending_audit_updates_unknown=True,
  consumed_model_decisions=len(c['decisions']),complete_SSL_boundaries=sum(v['ssl_steps']==6000 for v in chains.values()),
  complete_common_heads=sum(v['head_steps']==c['common_head_target'] for v in chains.values()),
  physical_own_training_workers_in_recorded_snapshot=physical_workers,physical_own_audits_in_recorded_snapshot=physical_audits,
  unknown_own_identities=unknown,remote_readonly=remote_result,
  LATEST_unchanged_during_observation=read(pointer)==latest,stderr_tail=stderr.read_text(encoding='utf-8',errors='replace')[-4000:],
  source_or_frozen_state_mutation=False,optimizer_updates_performed=0,decoder_audit_performed=False,
  metric_truth_or_quality_scoring_performed=False,launch_or_restart_performed=False,other_process_enumeration=False)
 return summary,contract,config,c

def update(summary,contract,config,c):
 out=HERE/('live_metadata_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex);out.mkdir()
 write(out/'OBSERVATION.json',summary)
 preserved=[FROZEN/'FREEZE.json',CONFIG,FROZEN/'STUDY_CONTRACT.json',FROZEN/'ROOT_LIVE_ADMISSION.json',
  HERE/'ROOT_SOURCE_REVIEW_v1.json',HERE/'ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json',
  BASE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json',HERE/'RAW_COORDINATE_AMENDMENT.json',
  TASK/'model_dream_cycle_v1/FREEZE_v3.json',TASK/'model_dream_cycle_v1/reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json']
 before={str(p):sha(p) for p in preserved}
 training=summary['physical_own_training_workers_in_recorded_snapshot']
 running=(training>0) if training is not None else None
 status=('invalid_execution_attention_not_negative_model_reward' if summary['attention'] else
  'closed_pending_root_scientific_review' if summary['closed'] else
  'complete_primary_feedback_awaiting_independent_model_decision' if summary['phase']=='await_model_decision' else
  'actual_native_staged_research_running' if running else 'native_staged_research_snapshot_no_current_training_claim')
 for name in ('CURRENT_STATE.json','SETTINGS.json'):
  p=TASK/name;value=read(p);(out/('BEFORE_'+name)).write_bytes(p.read_bytes())
  if value['active_phase']!='feature_contrastive_v1':
   historical={k:value[k] for k in list(value) if k.startswith(('active_phase_','whole_phase_','next_phase_','next_pipeline_'))}
   value['historical_metadata_before_feature_contrastive_activation']=historical
   for k in historical:del value[k]
   value['historical_model_dream_closed_updates']=102000
   value['historical_model_dream_root_closure']=str(TASK/'model_dream_cycle_v1/reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json')
   value['historical_model_dream_root_closure_sha256']=sha(TASK/'model_dream_cycle_v1/reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json')
  value.update(metadata_updated_at_utc=summary['at_utc'],active_phase='feature_contrastive_v1',active_phase_status=status,
   active_phase_runtime=summary['runtime'],live_state_authority=summary['LATEST_pointer'],frozen_runtime_state_authority=summary['snapshot']['path'],
   active_phase_immutable_state=dict(state_path=summary['snapshot']['path'],state_sha256=summary['snapshot']['sha256'],serial=summary['runtime_serial']),
   active_phase_snapshot_evidence=str(out/'OBSERVATION.json'),active_phase_snapshot_evidence_sha256=sha(out/'OBSERVATION.json'),
   active_phase_launch_receipt=summary['local_driver']['path'],active_phase_launch_receipt_sha256=summary['local_driver']['sha256'],
   active_phase_root_actual_live_review=str(ROOTLIVE),active_phase_root_actual_live_review_sha256=ROOTLIVE_SHA,
   active_phase_own_controller_identity=summary['local_driver_identity'],real_own_controller_identity=summary['local_driver_identity'],
   active_phase_controller_local_identity_status=summary['local_driver_status'],
   active_phase_own_controller_identity_authority=summary['local_driver']['path'],real_own_controller_identity_authority=summary['local_driver']['path'],
   real_source_and_recipe_freeze=str(FROZEN/'FREEZE.json'),real_source_and_recipe_freeze_sha256=contract['study_binding']['freeze_sha256'],
   active_phase_freeze_sha256=contract['study_binding']['freeze_sha256'],active_phase_source_bundle_sha256=contract['study_binding']['source_bundle_sha256'],
   active_phase_contract=str(FROZEN/'STUDY_CONTRACT.json'),active_phase_config=str(CONFIG),active_phase_config_sha256=CONFIG_SHA,
   active_phase_staging_receipt=str(HERE/'source_staging_v1/STAGING_RECEIPT.json'),active_phase_proposal_evidence=str(BASE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'),
   active_phase_proposal_sha256=contract['study_binding']['proposal_sha256'],active_phase_remote_root=config['transport']['remote_root'],
   active_phase_remote_output=config['transport']['remote_root']+'/outputs',remote_project=config['transport']['remote_root'],remote_python=config['transport']['remote_python'],
   max_gpu_workers=8,cpu_threads_each_gpu_worker=2,resource_cap_is_frozen_limit_not_current_worker_count=True,
   active_phase_scheduler_held_slots=summary['outstanding_intents_at_snapshot'],active_phase_managed_children_at_snapshot=summary['managed_children_at_snapshot'],
   current_worker_count=training,active_phase_worker_count_at_snapshot=training,active_phase_actual_audit_process_count_at_snapshot=summary['physical_own_audits_in_recorded_snapshot'],
   active_phase_queued_count_at_snapshot=summary['pending_not_inflight_chain_count'],current_worker_count_authority=str(out/'OBSERVATION.json'),
   active_phase_completed_research_updates_at_snapshot=summary['audited_optimizer_updates'],active_phase_audited_SSL_updates=summary['audited_SSL_updates'],
   active_phase_audited_head_updates=summary['audited_head_updates'],active_phase_actual_research_AdamW_updates=None,
   active_phase_actual_research_backward_calls=None,active_phase_audited_backward_calls=summary['audited_backward_calls'],
   active_phase_ongoing_updates_unknown=True,active_phase_completed_research_updates_alias_scope='Only source-bound audited-complete segments; ongoing optimizer steps unknown, excluded from this counter.',
   active_phase_update_accounting_scope='Audited complete SSL and head stages only; no file-presence or engineering counts.',
   active_phase_audited_segments=summary['audited_segments'],active_phase_saved_audit_completed_count_at_snapshot=summary['audited_saved_points'],
   active_phase_checked_SSL_boundaries=summary['complete_SSL_boundaries'],active_phase_checked_common_heads=summary['complete_common_heads'],
   active_phase_model_continuation_decisions=summary['consumed_model_decisions'],active_phase_attention=summary['attention'],
   active_phase_resource_observation=summary['remote_readonly'],GPU_research_training_currently_active=running,GPU_port_is_implemented_and_training=running,
   whole_phase_audit_completed=summary['closed'],whole_phase_root_review_closed=False,active_phase_root_scientific_review_closed=False,
   active_phase_root_scientific_review_pending=summary['closed'],active_phase_saved_filename_is_not_audit_evidence=True,
   active_phase_engineering_CUDA_updates=28,active_phase_engineering_production_CPU_updates=14,active_phase_engineering_primitive_CPU_updates=76,
   active_phase_engineering_updates_are_research=False,active_phase_check_script=str(Path(__file__).resolve()),active_phase_check_script_sha256=sha(__file__),
   active_phase_check_default_is_local_readonly=True,active_phase_check_remote_argument='--remote',active_phase_check_update_argument='--remote --update-metadata',
   active_phase_no_automatic_extension_beyond_freeze=True,normal_completed_workers_restart=False,old_completed_drivers_must_not_restart=True,
   active_phase_initial_admitted_updates=108000,active_phase_fixed_plan=dict(arms=['scratch_mae','random_frozen','identity_ssl_frozen','marginal_ssl_frozen'],
    scopes=list(contract['scopes']),SSL6000_arms=6,primary_HEAD6000_chains=12,max_workers=8,threads_per_worker=2,
    continuation_requires_all12_primary_audits_and_actual_observation_model_decision=True),
   active_phase_official_feedback_is_policy_reward=False,active_phase_quality_gain_claimed=False,complete_DreamRSI_RRSI_claimed=False,
   active_phase_end_to_end_cost_authority='Stage audited_available_cost_seconds; raw worker elapsed excludes fresh audit and transfer availability.',
   root_closure_sha256=None,active_phase_closed_normal_restart=False)
  pending=p.with_name(p.name+'.feature_pending');assert not pending.exists()
  pending.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');pending.replace(p)
 sup=TASK/'SUPERVISOR.txt';(out/'BEFORE_SUPERVISOR.txt').write_bytes(sup.read_bytes())
 header=(f'CURRENT ACTUAL SCIENTIFIC PHASE ({summary["at_utc"]}): feature_contrastive_v1\n'
  f'Status: {status}. Native driver23972 identity: {summary["local_driver_status"]}. Attention: {summary["attention"]}\n'
  f'Actual recorded-snapshot training workers={training}; audit processes={summary["physical_own_audits_in_recorded_snapshot"]}; pending non-inflight chains={summary["pending_not_inflight_chain_count"]}. Cap8/thread2 is a limit.\n'
  f'Freeze: {FROZEN / "FREEZE.json"}\nSHA256: {contract["study_binding"]["freeze_sha256"]}\n'
  f'Runtime LATEST: {summary["LATEST_pointer"]}\nActual immutable snapshot: {summary["snapshot"]["path"]}\n'
  f'Audited complete science updates={summary["audited_optimizer_updates"]} (SSL{summary["audited_SSL_updates"]}+head{summary["audited_head_updates"]}); audited savepoints={summary["audited_saved_points"]}. Ongoing optimizer updates are unknown, not zero.\n'
  'Fixed initial scope:6 feature-only SSL6000 plus12 primary heads6000, total108000 admitted updates; this is not a completion count. All12 heads/audits/local feedback precede model continuation decision.\n'
  'Query truth remains local metric_only and absent from both stage capsules; official score is not model reward. Engineering CUDA28/productionCPU14/primitiveCPU76 are separate from science.\n'
  f'Read-only observer: {Path(__file__).resolve()} (default local; --remote reads only own recorded PIDs and aggregate resources; --remote --update-metadata refreshes mutable supervision).\n'
  'Do not use old energy/SAM/modelDream progress updaters for the current phase. Do not restart old closed controllers, current active children, or failed executions.\n'
  'Old modelDream102000 fold batch, SAM2000 and fullFIT diagnostic2000 remain separate immutable histories. Mini diagnostic remains ready/not uploaded/recommendedfalse; daily5/Oct5 20:00/Oct7 23:59 official rules remain in CURRENT.\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
 sup.write_text(header+sup.read_text(encoding='utf-8'),encoding='utf-8')
 after={str(p):sha(p) for p in preserved};assert before==after
 receipt=dict(schema='feature_live_mutable_metadata_receipt_v1',at_utc=summary['at_utc'],observation=ref(out/'OBSERVATION.json'),
  immutable_before=before,immutable_after=after,metadata_hashes={n:sha(TASK/n) for n in ('CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt')},
  optimizer_or_audit_or_score_or_launch_performed=False)
 write(out/'RECEIPT.json',receipt);return ref(out/'RECEIPT.json')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--remote',action='store_true');p.add_argument('--update-metadata',action='store_true');a=p.parse_args()
 summary,contract,config,c=observe(a.remote)
 receipt=update(summary,contract,config,c) if a.update_metadata else None
 print(json.dumps(dict(observation=summary,metadata_receipt=receipt),ensure_ascii=False,allow_nan=False))
